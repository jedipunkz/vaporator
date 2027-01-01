// Package input reads the texts to score and checks all of them before any
// request to an LLM.
package input

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/jedipunkz/vaporator/internal/facts"
)

// Case is a trusted text (Ref) and a generated one (Hyp).
type Case struct {
	ID       string
	Ref, Hyp string
	RefFacts *facts.Facts // nil: extract them from Ref
}

// read returns the content of path. "-" means stdin.
func read(path string, stdin io.Reader) ([]byte, error) {
	var b []byte
	var err error
	if path == "-" {
		b, err = io.ReadAll(stdin)
	} else {
		b, err = os.ReadFile(path)
	}
	if err != nil {
		return nil, err
	}
	return bytes.TrimPrefix(b, []byte("\ufeff")), nil
}

// Pair reads one case from two text files.
func Pair(refPath, hypPath string, stdin io.Reader) (Case, error) {
	if refPath == "-" && hypPath == "-" {
		return Case{}, errors.New("only one of --ref and --hyp can be stdin")
	}
	var c Case
	for _, f := range []struct {
		path string
		text *string
	}{{refPath, &c.Ref}, {hypPath, &c.Hyp}} {
		b, err := read(f.path, stdin)
		if err != nil {
			return Case{}, err
		}
		if !utf8.Valid(b) {
			return Case{}, fmt.Errorf("%s: not UTF-8", f.path)
		}
		*f.text = strings.TrimSpace(string(b))
		if *f.text == "" {
			return Case{}, fmt.Errorf("%s: empty text", f.path)
		}
	}
	return c, nil
}

// Cases reads JSON Lines. It reports every bad line, not only the first.
func Cases(path string, stdin io.Reader) ([]Case, error) {
	var out []Case
	seen := map[string]int{}
	err := lines(path, stdin, func(n int, line []byte) error {
		var r struct {
			ID       string          `json:"id"`
			Ref      string          `json:"ref"`
			Hyp      string          `json:"hyp"`
			RefFacts json.RawMessage `json:"ref_facts"`
		}
		// A misspelled ref_facts would cost a request and change the score.
		d := json.NewDecoder(bytes.NewReader(line))
		d.DisallowUnknownFields()
		if err := d.Decode(&r); err != nil {
			return err
		}
		if _, err := d.Token(); err != io.EOF {
			return errors.New("more than one JSON value")
		}
		c := Case{ID: strings.TrimSpace(r.ID), Ref: strings.TrimSpace(r.Ref), Hyp: strings.TrimSpace(r.Hyp)}
		switch {
		case c.ID == "":
			return errors.New("id is empty")
		case strings.ContainsFunc(c.ID, unicode.IsControl):
			return errors.New("id has a control character")
		case seen[c.ID] > 0:
			return fmt.Errorf("id %q is already on line %d", c.ID, seen[c.ID])
		case c.Ref == "":
			return errors.New("ref is empty")
		case c.Hyp == "":
			return errors.New("hyp is empty")
		}
		seen[c.ID] = n
		if len(r.RefFacts) > 0 && string(r.RefFacts) != "null" {
			f, err := facts.ParseFacts(r.RefFacts)
			if err != nil {
				return fmt.Errorf("ref_facts: %w", err)
			}
			c.RefFacts = f
		}
		out = append(out, c)
		return nil
	})
	return out, err
}

// Corpus reads the trusted texts of JSON Lines. Other keys are allowed, so the
// file can be one that Cases reads.
func Corpus(path string) ([]string, error) {
	var out []string
	err := lines(path, nil, func(_ int, line []byte) error {
		var r struct {
			Ref string `json:"ref"`
		}
		if err := json.Unmarshal(line, &r); err != nil {
			return err
		}
		if r.Ref = strings.TrimSpace(r.Ref); r.Ref == "" {
			return errors.New("ref is empty")
		}
		out = append(out, r.Ref)
		return nil
	})
	return out, err
}

func lines(path string, stdin io.Reader, f func(n int, line []byte) error) error {
	b, err := read(path, stdin)
	if err != nil {
		return err
	}
	var errs []error
	count := 0
	for i, line := range bytes.Split(b, []byte("\n")) {
		if line = bytes.TrimSpace(line); len(line) == 0 {
			continue
		}
		count++
		err := errors.New("not UTF-8")
		if utf8.Valid(line) {
			err = f(i+1, line)
		}
		if err != nil {
			errs = append(errs, fmt.Errorf("%s:%d: %w", path, i+1, err))
		}
	}
	if count == 0 {
		return fmt.Errorf("%s: no lines", path)
	}
	return errors.Join(errs...)
}
