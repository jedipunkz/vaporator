package main

import (
	"slices"
	"testing"

	"github.com/gomlx/compute-onnx/support/protos"
)

func TestCut(t *testing.T) {
	node := func(out string, in ...string) *protos.NodeProto {
		return &protos.NodeProto{Input: in, Output: []string{out}}
	}
	g := &protos.GraphProto{
		Node:        []*protos.NodeProto{node("a", "ids", "w1"), node("b", "a", "a"), node("c", "b", "w2", "mask")},
		Initializer: []*protos.TensorProto{{Name: "w1"}, {Name: "w2"}},
		Input:       []*protos.ValueInfoProto{{Name: "ids"}, {Name: "mask"}},
		Output:      []*protos.ValueInfoProto{{Name: "c"}},
	}
	if err := cut(g, "none", 4); err == nil {
		t.Error("an unknown tensor gave no error")
	}
	if err := cut(g, "b", 4); err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, n := range g.Node {
		got = append(got, n.Output...)
	}
	for _, x := range g.Initializer {
		got = append(got, x.GetName())
	}
	for _, x := range slices.Concat(g.Input, g.Output) {
		got = append(got, x.GetName())
	}
	if want := []string{"a", "b", "w1", "ids", "b"}; !slices.Equal(got, want) {
		t.Errorf("kept %q, want %q", got, want)
	}
}
