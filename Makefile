IMAGE ?= used-cars-api:latest
PORT  ?= 8000
NAME  ?= used-cars-api
STRICT ?= true

build:
	docker build -t $(IMAGE) .

# -d for detached
# -it for interactive

run:
	docker run --rm --name $(NAME) \
		-e STRICT_VALIDATION=$(STRICT) \
		-p $(PORT):8000 \
		$(IMAGE)

build-run: build run

stop:
	docker stop $(NAME) || true
