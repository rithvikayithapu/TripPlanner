# Makefile for agentic trip planner

.PHONY: install playground test

install:
	uv sync

playground:
	@echo "Starting agents-cli playground..."
	uv run adk web app --host 127.0.0.1 --port 8080 --allow_origins http://localhost:8080

test:
	@echo "Running agent test..."
	agents-cli run "Plan a 3-day trip with a budget of 2500 dollars"
