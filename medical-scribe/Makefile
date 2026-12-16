# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Medical Scribe: `export HF_TOKEN=...`, `make up` (REGISTRY=false to build from source). See README.md.

SHELL := /bin/bash
COMPOSE := docker compose

# true: run the published images; false: build them from source.
REGISTRY ?= true
REGISTRY_URL ?= intel/
TAG ?= latest
BIND_ADDRESS ?= 127.0.0.1
UI_PORT ?= 8080
# Device access: host render/video groups and the NPU, when present.
RENDER_GID ?= $(shell getent group render | cut -d: -f3)
VIDEO_GID ?= $(shell getent group video | cut -d: -f3)
NPU_DEVICE ?= $(if $(wildcard /dev/accel/accel0),/dev/accel/accel0,/dev/null)
export REGISTRY_URL TAG BIND_ADDRESS UI_PORT RENDER_GID VIDEO_GID NPU_DEVICE

.DEFAULT_GOAL := help
.PHONY: help setup build pull download-models up down restart logs status

help: ## List the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-14s %s\n", $$1, $$2}'

setup: ## Create the host folders
	@mkdir -p models/text-generation logs metrics data/encounter-store data/speech-to-text

build: setup ## Build the app images from source
	$(COMPOSE) build

pull: setup ## Pull the published images (REGISTRY_URL, TAG; OVMS, metrics)
	$(COMPOSE) pull --ignore-pull-failures

download-models: setup ## Download the models in configs/model-config.yaml (OEP model-download)
	@[ -n "$$HF_TOKEN" ] || { echo "HF_TOKEN is empty: export HF_TOKEN=hf_..."; exit 1; }
	$(COMPOSE) --profile download up -d --wait model-download
	@status=0; \
	$(COMPOSE) run --rm --no-deps -e AUDIO_ANALYZER_MODEL_DOWNLOAD_URL=http://model-download:8000 \
		-e AUDIO_ANALYZER_MODEL_DIRECT_DOWNLOAD=false audio-analyzer download || status=$$?; \
	[ $$status -ne 0 ] || $(COMPOSE) --profile download exec -T model-download \
		/opt/.venv/bin/python /opt/scribe/download_llm.py || status=$$?; \
	$(COMPOSE) --profile download rm -sf model-download; \
	exit $$status

up: setup ## Start every service and wait until healthy (REGISTRY=true|false)
	@[ -n "$$HF_TOKEN" ] || { echo "HF_TOKEN is empty: export HF_TOKEN=hf_..."; exit 1; }
	@if [ "$(REGISTRY)" = "true" ]; then \
		echo "Using registry images ($(REGISTRY_URL)hl-ai-medical-scribe-*:$(TAG))..."; \
		$(COMPOSE) up -d --wait --pull missing --no-build --remove-orphans; \
	else \
		echo "Building local images from source..."; \
		$(COMPOSE) up -d --wait --build --remove-orphans; \
	fi
	@echo "Medical Scribe: http://$(BIND_ADDRESS):$(UI_PORT)"

down: ## Stop and remove the containers (models and data stay)
	$(COMPOSE) down

restart: ## Restart every service
	$(COMPOSE) restart

logs: ## Follow the logs (make logs SERVICE=scribe-aggregator for one)
	$(COMPOSE) logs -f --tail=100 $(SERVICE)

status: ## Container state and health
	$(COMPOSE) ps --format 'table {{.Service}}\t{{.State}}\t{{.Status}}'
