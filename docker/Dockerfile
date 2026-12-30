# Training image of easy-torch-trainer: NGC PyTorch plus the Hugging Face training stack.
# 26.11 is the last release on Python 3.12; it ships PyTorch 2.15 and CUDA 13.5.
FROM nvcr.io/nvidia/pytorch:26.11-py3@sha256:0d31ce7e80cda1b1f07357004530a2f41d6754a6ddae28af508134c63c59fe0b

COPY requirements.txt /opt/easy-torch-trainer/requirements.txt

# NGC pins every package it installed in constraint.txt. Those pins stay in force, except for the
# packages that requirements.txt sets itself. The build fails if the NGC build of PyTorch changes or a
# new dependency conflict appears. Imports need the GPU driver, so the tests check them after the build.
# torchtitan is removed: nothing here uses it, and it only accepts a datasets release that is too old for
# the current transformers.
RUN set -eu; \
    torch_before="$(pip show torch | grep '^Version')"; \
    pip check > /tmp/conflicts_before || true; \
    names="$(grep -oE '^[A-Za-z0-9_.-]+' /opt/easy-torch-trainer/requirements.txt | paste -sd'|')"; \
    sed -i -E "/^(${names})([^A-Za-z0-9_.-]|\$)/Id" /etc/pip/constraint.txt; \
    pip uninstall --yes torchtitan; \
    pip install --no-cache-dir -r /opt/easy-torch-trainer/requirements.txt; \
    test "$(pip show torch | grep '^Version')" = "${torch_before}"; \
    pip check > /tmp/conflicts_after || true; \
    if grep -vxFf /tmp/conflicts_before /tmp/conflicts_after; then exit 1; fi; \
    rm /tmp/conflicts_before /tmp/conflicts_after

# Models, datasets and accelerated code from the Hugging Face Hub are never downloaded implicitly.
ENV HF_HUB_OFFLINE=1 \
    USE_HUB_KERNELS=NO \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false

COPY --chmod=755 entrypoint.sh /opt/easy-torch-trainer/entrypoint.sh
ENTRYPOINT ["/opt/easy-torch-trainer/entrypoint.sh"]
