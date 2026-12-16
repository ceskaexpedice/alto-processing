# syntax=docker/dockerfile:1
# EPUBCheck (W3C) kontroluje každý vydaný EPUB. Je jen v Javě, proto se tu z JDK vyřízne
# minimální Java jen s moduly, které EPUBCheck potřebuje (jdeps), a do obrazu jde jen ta.
FROM eclipse-temurin:21-jdk AS epubcheck
ARG EPUBCHECK_VERSION=5.2.1
ARG EPUBCHECK_SHA256=0532f6291faa2bb729dd253f958868a2a57dbd2c32f881a97c7c980c5940309e
RUN apt-get update && apt-get install -y --no-install-recommends unzip && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL -o /tmp/epubcheck.zip "https://github.com/w3c/epubcheck/releases/download/v${EPUBCHECK_VERSION}/epubcheck-${EPUBCHECK_VERSION}.zip" \
    && echo "${EPUBCHECK_SHA256}  /tmp/epubcheck.zip" | sha256sum -c - \
    && unzip -q /tmp/epubcheck.zip -d /opt && mv /opt/epubcheck-${EPUBCHECK_VERSION} /opt/epubcheck \
    && jlink --add-modules java.base,java.compiler,java.desktop,java.security.jgss,java.sql,jdk.unsupported,java.xml,java.logging,java.naming,jdk.charsets \
       --strip-debug --no-man-pages --no-header-files --compress=zip-6 --output /opt/jre

FROM python:3.10-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY --from=epubcheck /opt/jre /opt/jre
COPY --from=epubcheck /opt/epubcheck /opt/epubcheck
ENV PATH=/opt/jre/bin:$PATH \
    APL_EPUBCHECK_JAR=/opt/epubcheck/epubcheck.jar \
    APL_EPUBCHECK_REQUIRED=true

WORKDIR /app

# System deps for building TypeScript bundle + runtime
RUN apt-get update && \
    apt-get install -y --no-install-recommends nodejs npm && \
    rm -rf /var/lib/apt/lists/*

# Install Python deps first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Install Node dependencies and build the TS dist (needed for TypeScript comparison)
RUN npm ci && npx tsc

ENV ALTO_WEB_ENVIRONMENT=production

EXPOSE 8080

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--app-dir", "."]
