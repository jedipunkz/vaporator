package main

import (
	"net/http"
	"net/http/httptest"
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

func TestFetch(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/file" {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write([]byte("abc"))
	}))
	defer srv.Close()
	const sum = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" // of abc
	if b, err := fetch(t.Context(), srv.URL+"/file", sum); err != nil || string(b) != "abc" {
		t.Errorf("got %q, %v", b, err)
	}
	if _, err := fetch(t.Context(), srv.URL+"/file", "00"); err == nil {
		t.Error("a wrong checksum gave no error")
	}
	if _, err := fetch(t.Context(), srv.URL+"/none", sum); err == nil {
		t.Error("a missing file gave no error")
	}
}
