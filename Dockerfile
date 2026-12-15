# MOZI Train Console: stdlib Python web server + ssh client. No GPU or training stack needed on this side.
FROM python:3.12-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends openssh-client tar ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY *.py ./
COPY remote/ remote/
COPY static/ static/
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh
ENV CONSOLE_CONFIG=/app/config.toml PYTHONUNBUFFERED=1
EXPOSE 8090
VOLUME ["/data"]
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8090/static/style.css',timeout=4)" || exit 1
ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["python", "server.py"]
