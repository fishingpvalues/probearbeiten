FROM python:3.12-slim
COPY vllm_sim.py gpu_operator_sim.py /opt/vllm-sim/
RUN printf '#!/bin/sh\nexec python3 -u /opt/vllm-sim/vllm_sim.py "$@"\n' > /usr/local/bin/vllm \
 && chmod +x /usr/local/bin/vllm
USER 65534
EXPOSE 8000
ENTRYPOINT ["vllm", "serve"]
