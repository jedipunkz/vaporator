.PHONY: all build test vet clean model

all: vet test build

build:
	go build ./cmd/vaporator

test:
	go test ./...

vet:
	go vet ./...

clean:
	rm -f vaporator

# The model for BERTScore.
model: model/model.onnx

model/model.onnx:
	go run ./scripts/bertmodel model
