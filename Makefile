.PHONY: all build test vet clean

all: vet test build

build:
	go build ./cmd/vaporator

test:
	go test ./...

vet:
	go vet ./...

clean:
	rm -f vaporator
