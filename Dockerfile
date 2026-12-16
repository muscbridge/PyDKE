# syntax=docker/dockerfile:1
# Install the same wheel distributed to native Python users. See docker/RELEASE.md.
FROM ubuntu:24.04 AS python-build
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_NO_CACHE=1
# NumPy 1.26.4 needs a source build for CPython 3.14.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl build-essential gfortran libopenblas-dev pkg-config
WORKDIR /opt/pydke
COPY pyproject.toml uv.lock ./
RUN uv python install 3.14.5 && uv sync --python 3.14.5 --frozen --no-dev --no-install-project
COPY dist/pydke-2.0.1-py3-none-any.whl dist/pydke-2.0.1-py3-none-any.whl.sha256 ./
RUN --network=none wheel=pydke-2.0.1-py3-none-any.whl && \
    test "$(sha256sum "$wheel")" = "$(cat "$wheel.sha256")" && \
    uv pip install --python .venv/bin/python --no-index --no-deps "./$wheel" && \
    uv pip check --python .venv/bin/python && \
    ln -s pydke .venv/bin/pyDKE

FROM ubuntu:24.04
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
LABEL org.opencontainers.image.title="NeuroDock" \
      org.opencontainers.image.version="2.0.1" \
      org.opencontainers.image.vendor="MUSC BRIDGE" \
      org.opencontainers.image.description="Diffusion MRI pipeline for noncommercial research only. See /opt/pydke/NOTICE.md for terms and source information." \
      org.opencontainers.image.source="https://github.com/muscbridge/PyDKE" \
      org.opencontainers.image.url="https://github.com/muscbridge/PyDKE/releases/tag/v2.0.1"
ENV FSLDIR=/usr/local/fsl FSLOUTPUTTYPE=NIFTI_GZ LANG=C.UTF-8
RUN test "$(dpkg --print-architecture)" = amd64 && apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ca-certificates curl wget file dc git tar bzip2 mrtrix3=3.0.4-1build2 python3 python3-venv \
      libopenblas0-pthread libgomp1 libquadmath0 libgtk2.0-0 mesa-utils libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*
# Keep the full FSL installation, including its license and original source.
RUN curl --proto '=https' --proto-redir '=https' -fsSL --retry 4 \
      https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/releases/fslinstaller.py -o /tmp/fslinstaller.py && \
    python3 /tmp/fslinstaller.py -d "$FSLDIR" -V 6.0.7.18 --skip_registration && \
    test "$(cat "$FSLDIR/etc/fslversion")" = 6.0.7.18 && \
    rm /tmp/fslinstaller.py
COPY --from=python-build /opt/python/ /opt/python/
COPY --from=python-build /opt/pydke/.venv/ /opt/pydke/.venv/
COPY --from=python-build /opt/pydke/pydke-2.0.1-py3-none-any.whl.sha256 /opt/pydke/
COPY docker/NOTICE.md /opt/pydke/NOTICE.md
COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/pydke-entrypoint
ENV PATH="/opt/pydke/.venv/bin:/usr/local/fsl/share/fsl/bin:/usr/lib/mrtrix3/bin:${PATH}" \
    MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
RUN cp /opt/pydke/.venv/lib/python3.14/site-packages/pydke-2.0.1.dist-info/licenses/LICENSE /opt/pydke/LICENSE && \
    useradd --create-home --shell /bin/bash bridge && install -d -o bridge -g bridge /data
USER bridge
WORKDIR /data
RUN --network=none test "$(pydke-entrypoint --version)" = 2.0.1 && pydke-entrypoint --help >/dev/null
ENTRYPOINT ["/usr/local/bin/pydke-entrypoint"]
CMD ["--help"]
