package spice

import (
	"math"
	"testing"

	"github.com/jedipunkz/vaporator/internal/metrics"
)

func TestScore(t *testing.T) {
	tok, err := metrics.NewTokenizer()
	if err != nil {
		t.Fatal(err)
	}
	ja := Graph{Objects: []string{"ログ", "ＤＢ"}, Attributes: []Attribute{{"ログ", "削除した"}, {"DB", "復旧した"}}}
	en := Graph{Objects: []string{"the alert"}, Attributes: []Attribute{{"the service", "recovered"}}}
	enNot := Graph{Attributes: []Attribute{{"service", "hasn't recovered"}}}
	for _, tt := range []struct {
		name     string
		lang     metrics.Language
		ref, hyp Graph
		want     float64
	}{
		{"tense does not count", metrics.Japanese, ja, Graph{Objects: []string{"ログ", "db"}, Attributes: []Attribute{{"ログ", "削除する"}, {"DB", "復旧しました"}}}, 1},
		{"negation counts", metrics.Japanese, ja, Graph{Objects: []string{"ログ", "DB"}, Attributes: []Attribute{{"ログ", "削除した"}, {"DB", "復旧していない"}}}, 0.75},
		{"an object is not an attribute", metrics.Japanese, ja, Graph{Objects: []string{"ログ"}}, 0.4},
		{"English articles, plurals and tense do not count", metrics.English, en, Graph{Objects: []string{"alerts"}, Attributes: []Attribute{{"a service", "had recovered"}}}, 1},
		{"English negation counts", metrics.English, en, Graph{Objects: []string{"alert"}, Attributes: []Attribute{{"service", "hasn't recovered"}}}, 0.5},
		{"English contractions are the same negation", metrics.English, enNot, Graph{Attributes: []Attribute{{"service", "has not recovered"}}}, 1},
	} {
		if got, ok := Score(tok, tt.lang, tt.hyp, tt.ref); !ok || math.Abs(got-tt.want) > 1e-9 {
			t.Errorf("%s: got %v %v, want %v", tt.name, got, ok, tt.want)
		}
	}
	if _, ok := Score(tok, metrics.Japanese, Graph{}, Graph{}); ok {
		t.Error("two empty graphs have a score")
	}
}
