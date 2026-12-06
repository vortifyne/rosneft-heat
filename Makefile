.DEFAULT_GOAL := help

.PHONY: help docker-image \
        docker-debug docker-release docker-test \
        local-debug local-release local-test report clean clean-deps

DOCKER_IMAGE ?= heat-env
JOBS ?= 4

DOCKER_RUN = docker run --rm \
	--user $(shell id -u):$(shell id -g) \
	-v "$(CURDIR):$(CURDIR)" \
	-v vcpkg-cache:/var/cache/vcpkg \
	-w "$(CURDIR)" \
	-e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
	-e MKL_NUM_THREADS=1 -e BLIS_NUM_THREADS=1 \
	$(DOCKER_IMAGE)

help:
	@echo "make {docker,local}-{debug,release,test} [JOBS=4]"
	@echo "make report | docker-image | clean | clean-deps"

docker-image:
	docker build -t $(DOCKER_IMAGE) .

docker-debug docker-release:
	$(DOCKER_RUN) bash -c 'cmake --preset $@ && cmake --build --preset $@ --parallel $(JOBS)'

local-debug:
	cmake --preset debug
	cmake --build --preset debug --parallel $(JOBS)

local-release:
	cmake --preset release
	cmake --build --preset release --parallel $(JOBS)

docker-test:
	$(DOCKER_RUN) bash -c 'cmake --preset docker-test && cmake --build --preset docker-test --parallel $(JOBS) && ctest --preset docker-test'

local-test:
	cmake --preset test
	cmake --build --preset test --parallel $(JOBS)
	ctest --preset test

report-old:
	latexmk -pdf -cd -outdir=../../build/report -interaction=nonstopmode -halt-on-error docs/report/report.tex

report:
	latexmk -pdf -cd -outdir=../../build/report_final -interaction=nonstopmode -halt-on-error docs/report_final/report.tex

report-final:
	make report

clean:
	rm -rf build/ compile_commands.json

clean-deps:
	rm -rf vcpkg_installed/
