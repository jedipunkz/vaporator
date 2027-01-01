// bertmodel downloads the model for BERTScore and keeps the first 9 of its 12
// layers, which is what bert_score uses.
//
//	go run ./scripts/bertmodel model
package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"time"

	"github.com/gomlx/compute-onnx/support/protos"
	"google.golang.org/protobuf/proto"
)

// A fixed revision, so that BERTScore does not change when the model does.
const base = "https://huggingface.co/Xenova/bert-base-multilingual-cased/resolve/17016e764a76e30ed904bc251df4510f27b7f23f/"

// files have their SHA-256. model.onnx is last, because make takes it as the
// sign that the others are there.
var files = []struct{ path, sum string }{
	{"config.json", "b90b21ac7b30f05a126e186a139097fb33e4ffbb92f5c83e741031c05989bbc9"},
	{"tokenizer.json", "bf1b59b7b11c95f194f51708d918eea378e09d05f84c0e1656dc5180e8117088"},
	{"tokenizer_config.json", "a4b08fb5ad902e90782fd47df204b6c21811944c52d65914237ab00f7d945c2b"},
	{"special_tokens_map.json", "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3"},
	{"onnx/model.onnx", "50b9295fd51d23948cf0dc652c478eccfdc62e28aef115c4ffdec60bbd168903"},
}

const (
	maxSize = 1 << 30                                                 // the model has 712 MB
	layer9  = "/bert/encoder/layer.8/output/LayerNorm/Add_1_output_0" // 0-based
	width   = 768                                                     // of a token vector
)

func main() {
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, "usage: bertmodel directory")
		os.Exit(2)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, os.Args[1]); err != nil {
		fmt.Fprintln(os.Stderr, "bertmodel:", err)
		os.Exit(1)
	}
}

func run(ctx context.Context, dir string) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	for _, f := range files {
		fmt.Fprintln(os.Stderr, "downloading", f.path)
		b, err := fetch(ctx, base+f.path, f.sum)
		if err != nil {
			return err
		}
		name := filepath.Base(f.path)
		if name == "model.onnx" {
			if b, err = cutModel(b); err != nil {
				return fmt.Errorf("%s: %w", f.path, err)
			}
		}
		if err := write(filepath.Join(dir, name), b); err != nil {
			return err
		}
	}
	return nil
}

// fetch downloads url and checks its SHA-256.
func fetch(ctx context.Context, url, sum string) ([]byte, error) {
	// Only the wait for the answer has a limit, because the download can take
	// long. Ctrl-C stops it.
	tr := http.DefaultTransport.(*http.Transport).Clone()
	tr.ResponseHeaderTimeout = 30 * time.Second
	defer tr.CloseIdleConnections()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	res, err := (&http.Client{Transport: tr}).Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = res.Body.Close() }()
	if res.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%s: %s", url, res.Status)
	}
	b, err := io.ReadAll(io.LimitReader(res.Body, maxSize))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", url, err)
	}
	if got := sha256.Sum256(b); hex.EncodeToString(got[:]) != sum {
		return nil, fmt.Errorf("%s: SHA-256 is %x, want %s", url, got, sum)
	}
	return b, nil
}

// write never leaves a partial file under the final name.
func write(path string, b []byte) error {
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func cutModel(b []byte) ([]byte, error) {
	var m protos.ModelProto
	if err := proto.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	if err := cut(m.GetGraph(), layer9, width); err != nil {
		return nil, err
	}
	return proto.Marshal(&m)
}

// cut makes output the only output of g, and drops all that it does not need.
func cut(g *protos.GraphProto, output string, width int64) error {
	producers := map[string]*protos.NodeProto{}
	for _, n := range g.GetNode() {
		for _, name := range n.Output {
			producers[name] = n
		}
	}
	if producers[output] == nil {
		return fmt.Errorf("no tensor %q, is this the right model?", output)
	}
	tensors := map[string]bool{}
	nodes := map[*protos.NodeProto]bool{}
	for todo := []string{output}; len(todo) > 0; {
		name := todo[len(todo)-1]
		todo = todo[:len(todo)-1]
		if tensors[name] {
			continue
		}
		tensors[name] = true
		if n := producers[name]; n != nil && !nodes[n] {
			nodes[n] = true
			todo = append(todo, n.Input...)
		}
	}

	g.Node = keep(g.Node, func(n *protos.NodeProto) bool { return nodes[n] })
	g.Initializer = keep(g.Initializer, func(t *protos.TensorProto) bool { return tensors[t.GetName()] })
	g.Input = keep(g.Input, func(v *protos.ValueInfoProto) bool { return tensors[v.GetName()] })
	g.ValueInfo = keep(g.ValueInfo, func(v *protos.ValueInfoProto) bool { return tensors[v.GetName()] })

	// hugot needs the shape of the output.
	dim := func(name string) *protos.TensorShapeProto_Dimension {
		return &protos.TensorShapeProto_Dimension{Value: &protos.TensorShapeProto_Dimension_DimParam{DimParam: name}}
	}
	g.Output = []*protos.ValueInfoProto{{
		Name: output,
		Type: &protos.TypeProto{Value: &protos.TypeProto_TensorType{TensorType: &protos.TypeProto_Tensor{
			ElemType: int32(protos.TensorProto_FLOAT),
			Shape: &protos.TensorShapeProto{Dim: []*protos.TensorShapeProto_Dimension{
				dim("batch"), dim("sequence"),
				{Value: &protos.TensorShapeProto_Dimension_DimValue{DimValue: width}},
			}},
		}}},
	}}
	return nil
}

func keep[T any](xs []T, ok func(T) bool) []T {
	var out []T
	for _, x := range xs {
		if ok(x) {
			out = append(out, x)
		}
	}
	return out
}
