package metrics

import (
	"regexp"
	"strings"
	"unicode"

	"github.com/ikawaha/kagome-dict/ipa"
	"github.com/ikawaha/kagome/v2/tokenizer"
	"github.com/kljensen/snowball/english"
)

// Dictionary names the dictionary that decides how words are split. Scores are
// comparable only when it is the same.
const Dictionary = "kagome-dict/ipa v1.2.7"

// Stemmer names the library that gives the dictionary form of English words.
const Stemmer = "kljensen/snowball v0.10.0"

// Language decides how a text is split into words.
type Language string

const (
	Japanese Language = "ja"
	English  Language = "en"
)

// Detect returns one language for texts that are compared with each other, so
// that both are split in the same way. Any kana or kanji makes it Japanese,
// because Japanese reports are full of English words.
func Detect(texts ...string) Language {
	for _, s := range texts {
		if strings.ContainsFunc(s, func(r rune) bool {
			return unicode.In(r, unicode.Hiragana, unicode.Katakana, unicode.Han)
		}) {
			return Japanese
		}
	}
	return English
}

// Punctuation is the part of speech of punctuation in the IPA dictionary. It is
// also the only one that English tokens get.
const Punctuation = "記号"

// Token is a word as written (Surface), its dictionary form (Base) and its
// part of speech in the IPA dictionary (POS). An English Surface is in lower
// case, and its Base is the stem.
type Token struct {
	Surface string
	Base    string
	POS     string
}

// Tokenizer splits text into words.
type Tokenizer struct{ t *tokenizer.Tokenizer }

func NewTokenizer() (*Tokenizer, error) {
	t, err := tokenizer.New(ipa.Dict(), tokenizer.OmitBosEos())
	if err != nil {
		return nil, err
	}
	return &Tokenizer{t}, nil
}

func (t *Tokenizer) Tokenize(s string, lang Language) []Token {
	if lang == English {
		return tokenizeEnglish(s)
	}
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

// englishToken is a word or one other character. A word keeps what joins its
// parts, as in weren't, 14:09, 3,200 and roll-back.
var englishToken = regexp.MustCompile(`[\p{L}\p{M}\p{N}]+(?:['.,:_-][\p{L}\p{M}\p{N}]+)*|\S`)

func tokenizeEnglish(s string) []Token {
	s = strings.ToLower(strings.ReplaceAll(s, "\u2019", "'"))
	var out []Token
	for _, w := range englishToken.FindAllString(s, -1) {
		t := Token{Surface: w, Base: w, POS: Punctuation}
		if strings.ContainsFunc(w, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsNumber(r) }) {
			t.Base, t.POS = english.Stem(w, true), ""
		}
		out = append(out, t)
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
