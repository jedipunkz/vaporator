package metrics

import (
	"strings"

	"github.com/ikawaha/kagome-dict/ipa"
	"github.com/ikawaha/kagome/v2/tokenizer"
)

// Dictionary names the dictionary that decides how words are split. Scores are
// comparable only when it is the same.
const Dictionary = "kagome-dict/ipa v1.2.7"

// Token is a word as written (Surface), its dictionary form (Base) and its
// part of speech in the IPA dictionary (POS).
type Token struct {
	Surface string
	Base    string
	POS     string
}

// Tokenizer splits Japanese text into words.
type Tokenizer struct{ t *tokenizer.Tokenizer }

func NewTokenizer() (*Tokenizer, error) {
	t, err := tokenizer.New(ipa.Dict(), tokenizer.OmitBosEos())
	if err != nil {
		return nil, err
	}
	return &Tokenizer{t}, nil
}

func (t *Tokenizer) Tokenize(s string) []Token {
	var out []Token
	for _, m := range t.t.Tokenize(s) {
		if strings.TrimSpace(m.Surface) == "" {
			continue
		}
		base, ok := m.BaseForm()
		if !ok || base == "*" {
			base = m.Surface
		}
		var pos string
		if p := m.POS(); len(p) > 0 {
			pos = p[0]
		}
		out = append(out, Token{Surface: m.Surface, Base: base, POS: pos})
	}
	return out
}

// Surfaces returns the words as written.
func Surfaces(ts []Token) []string {
	out := make([]string, len(ts))
	for i, t := range ts {
		out[i] = t.Surface
	}
	return out
}

// ngrams counts the n-grams of words.
func ngrams(words []string, n int) map[string]int {
	out := map[string]int{}
	for i := 0; i+n <= len(words); i++ {
		out[strings.Join(words[i:i+n], "\x00")]++
	}
	return out
}
