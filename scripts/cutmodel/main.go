// cutmodel keeps the first 9 of the 12 layers of multilingual BERT, which is
// what bert_score uses.
//
//	go run ./scripts/cutmodel full.onnx model/model.onnx
package main

import (
	"fmt"
	"os"

	"github.com/gomlx/compute-onnx/support/protos"
	"google.golang.org/protobuf/proto"
)

const (
	layer9 = "/bert/encoder/layer.8/output/LayerNorm/Add_1_output_0" // 0-based
	width  = 768                                                     // of a token vector
)

func main() {
	if len(os.Args) != 3 {
		fmt.Fprintln(os.Stderr, "usage: cutmodel full.onnx model/model.onnx")
		os.Exit(2)
	}
	if err := run(os.Args[1], os.Args[2]); err != nil {
		fmt.Fprintln(os.Stderr, "cutmodel:", err)
		os.Exit(1)
	}
}

func run(src, dst string) error {
	b, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	var m protos.ModelProto
	if err := proto.Unmarshal(b, &m); err != nil {
		return fmt.Errorf("%s: %w", src, err)
	}
	if err := cut(m.GetGraph(), layer9, width); err != nil {
		return fmt.Errorf("%s: %w", src, err)
	}
	if b, err = proto.Marshal(&m); err != nil {
		return err
	}
	return os.WriteFile(dst, b, 0o644)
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
