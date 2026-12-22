FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python generate_data_and_model.py
ENV HOST=0.0.0.0 PORT=5000
EXPOSE 5000
CMD ["python", "frontend/server.py"]
