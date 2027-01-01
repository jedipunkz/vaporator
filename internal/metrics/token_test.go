package metrics

import (
	"slices"
	"testing"
)

func TestDetect(t *testing.T) {
	for _, tt := range []struct {
		texts []string
		want  Language
	}{
		{[]string{"The API is down."}, English},
		{[]string{"決済 API"}, Japanese},
		{[]string{"The API is down.", "ダウン"}, Japanese},
		{[]string{"12%"}, English},
	} {
		if got := Detect(tt.texts...); got != tt.want {
			t.Errorf("%q: got %s, want %s", tt.texts, got, tt.want)
		}
	}
}

func TestTokenizeEnglish(t *testing.T) {
	tok, err := NewTokenizer()
	if err != nil {
		t.Fatal(err)
	}
	got := tok.Tokenize("The services weren\u2019t up at 14:09, and 3,200 (12.5%) requests failed.", English)
	want := []string{"the", "services", "weren't", "up", "at", "14:09", ",", "and", "3,200", "(", "12.5", "%", ")", "requests", "failed", "."}
	if s := Surfaces(got); !slices.Equal(s, want) {
		t.Errorf("got %q, want %q", s, want)
	}
	if got[1].Base != "servic" || got[14].Base != "fail" {
		t.Errorf("stems are %q and %q", got[1].Base, got[14].Base)
	}
}

// The expected BLEU comes from sacrebleu, which splits these texts by itself.
func TestEnglishAgainstPython(t *testing.T) {
	tok, err := NewTokenizer()
	if err != nil {
		t.Fatal(err)
	}
	ref := tok.Tokenize("The DB connection pool of the payment API was exhausted, and the error rate rose to 12%. We raised the pool limit, and the service recovered.", English)
	for _, tt := range []struct {
		hyp  string
		want float64
	}{
		{"The payment API ran out of database connections, so 12% of its requests failed. Increasing the connection limit fixed the incident.", 0.0704},
		{"The DB connection pool of the payment API was exhausted, and the error rate rose to 12%. We raised the pool limit, but the service hasn't recovered.", 0.8484},
	} {
		check(t, BLEU(Surfaces(tok.Tokenize(tt.hyp, English)), [][]string{Surfaces(ref)}), tt.want)
	}
}

func TestMETEORMatchesEnglishStems(t *testing.T) {
	tok, err := NewTokenizer()
	if err != nil {
		t.Fatal(err)
	}
	a, b := tok.Tokenize("requests failed", English), tok.Tokenize("request fails", English)
	check(t, METEOR(a, [][]Token{b}), METEOR(a, [][]Token{a}))
}
