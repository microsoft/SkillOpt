FROM python:3.12-slim@sha256:02108f5d322dd89f1c9e552442c25acb0543dfdbc455693a5599624f20d9155d
COPY wheels /opt/wheels
RUN pip install --no-index --find-links=/opt/wheels openpyxl==3.1.5 pandas==2.2.3 && rm -rf /opt/wheels
WORKDIR /app
