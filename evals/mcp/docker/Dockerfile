# syntax=docker/dockerfile:1
#
# Images for the opnca MCP agent evaluation (evals/mcp/README.md). Build from the
# repository root; run_eval.py does this for you:
#
#   docker build -f evals/mcp/docker/Dockerfile --target <base|cli_r|mcp> -t opnca-eval:<target> .
#
# The three arms differ only in what is added on top of `base`:
#   base   Claude Code, R (ggplot2, tidyverse readers, PKNCA), Python (numpy, scipy, pandas)
#   cli_r  base + the opnca binary, the opnca R package and the user guide
#   mcp    cli_r + /opt/opnca/mcp.json (the opnca MCP server); nothing else
#
# No credential is ever written into an image: the token reaches a container only as
# an environment variable on `docker run`.

ARG R_VERSION=4.5
FROM rocker/r-ver:${R_VERSION} AS base
ARG CLAUDE_CODE_VERSION=2.1.317
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git xz-utils \
      python3 python3-numpy python3-scipy python3-pandas \
      libpng-dev libfreetype6-dev libfontconfig1-dev libxml2-dev \
 && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
 && apt-get install -y --no-install-recommends nodejs \
 && rm -rf /var/lib/apt/lists/*
RUN npm install -g "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}" && npm cache clean --force
RUN install2.r --error --skipinstalled R6 jsonlite ggplot2 dplyr tidyr readr PKNCA
# Trials run as the host user with a throwaway HOME under /tmp (see run_eval.py).
ENV DISABLE_AUTOUPDATER=1 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
WORKDIR /work

# Build stage: the opnca CLI (with the MCP feature) and the R package from this checkout.
FROM base AS build
ARG RUST_VERSION=1.98.0
RUN apt-get update && apt-get install -y --no-install-recommends build-essential pkg-config \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "${RUST_VERSION}"
ENV PATH=/root/.cargo/bin:${PATH}
COPY . /src
WORKDIR /src
# The context has no .git, so the commit is passed in (run_eval.py sets it).
ARG OPNCA_BUILD_COMMIT=unknown
RUN OPNCA_BUILD_COMMIT="${OPNCA_BUILD_COMMIT}" cargo build --release -p opnca-cli --features mcp
# The same crate sync as scripts/sync_r_crates.sh (which needs a git checkout), into
# this throwaway copy of bindings/r only.
RUN set -eu; \
    for c in opnca-types opnca-policy opnca-backend-api opnca-backend-ndarray opnca-reference-engine \
             opnca-tensor-engine opnca-metric-graph opnca-likelihood opnca-validation opnca-io opnca-ml; do \
      rm -rf "bindings/r/src/rust/crates/$c"; cp -r "crates/$c" "bindings/r/src/rust/crates/$c"; \
      rm -rf "bindings/r/src/rust/crates/$c/target" "bindings/r/src/rust/crates/$c/tests/version_consistency.rs"; \
    done; \
    printf 'version=%s\ncommit=eval-image\n' "$(tr -d '[:space:]' < VERSION)" > bindings/r/src/rust/UPSTREAM; \
    bash bindings/r/.github/scripts/check-crate-versions.sh --fix || true; \
    rm -rf bindings/r/src/rust/target bindings/r/src/*.so bindings/r/src/*.o; \
    mkdir -p /opt/rlib && R CMD INSTALL -l /opt/rlib bindings/r

FROM base AS cli_r
COPY --from=build /src/target/release/opnca /usr/local/bin/opnca
COPY --from=build /opt/rlib/opnca /usr/local/lib/R/site-library/opnca
COPY docs/guide /opt/opnca/docs/guide
COPY README.md /opt/opnca/docs/README.md
RUN opnca --version && Rscript -e 'library(opnca); cat("opnca R", as.character(packageVersion("opnca")), "\n")'

FROM cli_r AS mcp
COPY evals/mcp/docker/mcp.json /opt/opnca/mcp.json
