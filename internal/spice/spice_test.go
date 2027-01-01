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
	ref := Graph{Objects: []string{"ログ", "ＤＢ"}, Attributes: []Attribute{{"ログ", "削除した"}, {"DB", "復旧した"}}}
	for _, tt := range []struct {
		name string
		hyp  Graph
		want float64
	}{
		{"tense does not count", Graph{Objects: []string{"ログ", "db"}, Attributes: []Attribute{{"ログ", "削除する"}, {"DB", "復旧しました"}}}, 1},
		{"negation counts", Graph{Objects: []string{"ログ", "DB"}, Attributes: []Attribute{{"ログ", "削除した"}, {"DB", "復旧していない"}}}, 0.75},
		{"an object is not an attribute", Graph{Objects: []string{"ログ"}}, 0.4},
	} {
		if got, ok := Score(tok, tt.hyp, ref); !ok || math.Abs(got-tt.want) > 1e-9 {
			t.Errorf("%s: got %v %v, want %v", tt.name, got, ok, tt.want)
		}
	}
	if _, ok := Score(tok, Graph{}, Graph{}); ok {
		t.Error("two empty graphs have a score")
	}
}
