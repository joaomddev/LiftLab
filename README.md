# 🏋️ Athlifyr Video Analysis API

> **Versão:** 2.0.0 | **Status:** [![Railway](https://img.shields.io/badge/deployed-Railway-blueviolet)](https://barbell-path-tracker-production.up.railway.app)

API de análise de vídeos de fitness com **tracking de barra** e **pose estimation** via OpenCV + MediaPipe.

---

## � Links Rápidos

| Recurso | URL |
|---|---|
| **Base URL (produção)** | `https://barbell-path-tracker-production.up.railway.app` |
| **Swagger UI** | https://barbell-path-tracker-production.up.railway.app/docs |
| **ReDoc** | https://barbell-path-tracker-production.up.railway.app/redoc |
| **Health Check** | https://barbell-path-tracker-production.up.railway.app/health |
| **Guia Integração Mobile** | [MOBILE_INTEGRATION_GUIDE.md](./MOBILE_INTEGRATION_GUIDE.md) |
| **Documentação Completa** | [docs/API_DOCUMENTATION.md](./docs/API_DOCUMENTATION.md) |
| **⛳ Golf Swing Analysis** | [docs/GOLF_ANALYSIS.md](./docs/GOLF_ANALYSIS.md) |

---

## 📡 Endpoints Disponíveis

| Método | Endpoint | Descrição |
|---|---|---|
| `GET` | `/health` | Status da API |
| `POST` | `/analyze/full` | Tracking de barra + pose corporal (vista de perfil) |
| `POST` | `/analyze/body` | Apenas pose corporal (qualquer ângulo) |
| `POST` | `/analyze/full/url` | Análise completa via URL presigned (B2) |
| `POST` | `/analyze/body/url` | Análise corporal via URL presigned (B2) |
| `POST` | `/analyze/golf/url` | ⛳ Análise de swing de golf via URL ([docs](./docs/GOLF_ANALYSIS.md)) |
| `GET` | `/download/{filename}` | Download do vídeo processado |

> ⚠️ Os endpoints `/detect` e `/track` da v1 foram **removidos**. Usar `/analyze/full` e `/analyze/body`.

---

## ⚡ Quick Start

### POST `/analyze/full` — Análise Completa

Tracking da barra + esqueleto de perfil. Ideal para: **Deadlift, Squat, Clean, Snatch**.

```bash
curl -X POST https://barbell-path-tracker-production.up.railway.app/analyze/full \
  -F "video=@lifting_video.mp4" \
  -F "seed_x=512" \
  -F "seed_y=384" \
  -F "seed_frame=0" \
  -F "show_angles=true" \
  -F "auto_detect=true" \
  -F "max_duration_sec=20"
```

**Parâmetros:**

| Campo | Tipo | Obrigatório | Default | Descrição |
|---|---|---|---|---|
| `video` | File | ✅ | — | Vídeo de perfil (.mp4, .mov, .avi, .mkv, .webm, .3gp) |
| `seed_x` | int | ✅ | — | Coordenada X do toque do utilizador no disco |
| `seed_y` | int | ✅ | — | Coordenada Y do toque do utilizador no disco |
| `seed_frame` | int | ❌ | `0` | Frame onde o ponto foi selecionado |
| `show_angles` | bool | ❌ | `true` | Desenhar ângulos no vídeo |
| `auto_detect` | bool | ❌ | `true` | Refinar centro do disco automaticamente |
| `max_duration_sec` | float | ❌ | `20.0` | Duração máxima a processar (máx: 30s) |

**Resposta (200 OK):**

```json
{
  "success": true,
  "message": "Análise completa! Tracking: ✓, Pose: 95%",
  "video_url": "/download/full_abc12345.mp4",
  "tracking_success": true,
  "auto_detected": true,
  "detected_center_x": 512,
  "detected_center_y": 384,
  "detected_radius": 45,
  "total_travel_px": 580.5,
  "max_vertical_displacement_px": 420.3,
  "max_horizontal_displacement_px": 85.2,
  "frames_processed": 180,
  "frames_with_pose": 171,
  "pose_detection_rate": 95.0,
  "duration_sec": 6.0,
  "average_angles": {
    "left_knee": 145.2,
    "right_knee": 147.8,
    "left_hip": 165.3,
    "right_hip": 163.9,
    "left_elbow": 172.1,
    "right_elbow": 170.5,
    "left_shoulder": 45.2,
    "right_shoulder": 43.8,
    "left_ankle": 88.5,
    "right_ankle": 87.2,
    "torso_inclination": 12.5
  },
  "skeleton_frames": [ "..." ]
}
```

---

### POST `/analyze/body` — Análise Corporal

Apenas pose estimation, sem tracking de barra. Ideal para: **Mobilidade, Yoga, Form check**.

```bash
curl -X POST https://barbell-path-tracker-production.up.railway.app/analyze/body \
  -F "video=@exercise_video.mp4" \
  -F "show_angles=true" \
  -F "max_duration_sec=20"
```

**Parâmetros:**

| Campo | Tipo | Obrigatório | Default | Descrição |
|---|---|---|---|---|
| `video` | File | ✅ | — | Vídeo (.mp4, .mov, .avi, .mkv, .webm, .3gp) |
| `show_angles` | bool | ❌ | `true` | Desenhar ângulos no vídeo |
| `max_duration_sec` | float | ❌ | `20.0` | Duração máxima a processar (máx: 30s) |
| `include_skeleton_3d` | bool | ❌ | `false` | Incluir dados 3D por frame (aumenta payload) |

> ⚡ **Mais simples!** Não precisa de coordenadas — basta enviar o vídeo.

**Resposta (200 OK):**

```json
{
  "success": true,
  "message": "Análise corporal completa! Pose detectada em 98% dos frames",
  "video_url": "/download/body_xyz98765.mp4",
  "frames_processed": 150,
  "frames_with_pose": 147,
  "pose_detection_rate": 98.0,
  "duration_sec": 5.0,
  "average_angles": {
    "left_knee": 170.5,
    "right_knee": 168.2,
    "torso_inclination": 175.8
  },
  "skeleton_frames": [ "..." ]
}
```

---

### GET `/download/{filename}` — Download do Vídeo

```bash
curl -O https://barbell-path-tracker-production.up.railway.app/download/full_abc12345.mp4
```

> ⏰ Os vídeos são eliminados automaticamente ao fim de **~1 minuto**. Fazer o download imediatamente após receber a `video_url`.

---

## 🚦 Limites e Configurações

| Parâmetro | Valor |
|---|---|
| Tamanho máximo do ficheiro | **100 MB** |
| Duração máxima por request | **30 segundos** de vídeo |
| Timeout de processamento | **300 segundos** (5 min) |
| Jobs simultâneos | **3** |
| Formatos suportados | mp4, m4v, mov, avi, mkv, webm, 3gp, flv, ts |

---

## 🔴 Códigos de Erro

| HTTP | Causa | Solução |
|---|---|---|
| `400` | Formato inválido / ficheiro corrompido / vídeo demasiado longo | Verificar formato e duração |
| `422` | Parâmetro obrigatório em falta | Verificar `seed_x`, `seed_y` |
| `503` | API sobrecarregada (demasiados jobs simultâneos) | Retry com backoff exponencial |
| `504` | Timeout — processamento demorou >300s | Usar vídeo mais curto |
| `500` | Erro interno | Reportar ao backend |

---

## 🛠️ Desenvolvimento Local

### Pré-requisitos

- Python 3.11+
- ffmpeg instalado no sistema

### Instalação

```bash
git clone https://github.com/palhinhax/barbell-path-tracker.git
cd barbell-path-tracker

python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

pip install -r requirements.txt
```

### Arrancar o servidor

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Com Docker

```bash
# Build + Run
docker-compose up -d

# Ver logs
docker-compose logs -f
```

### Variáveis de Ambiente

| Variável | Default | Descrição |
|---|---|---|
| `PORT` | `8000` | Porta do servidor |
| `PROCESSING_TIMEOUT_SEC` | `300` | Timeout de processamento (segundos) |
| `WORKER_THREADS` | `4` | Threads para processamento CPU |
| `MAX_CONCURRENT_JOBS` | `3` | Máximo de jobs em paralelo |
| `VIDEO_RETENTION_SEC` | `60` | Tempo de retenção dos vídeos processados (segundos) |

---

## 🧪 Testes

```bash
pytest tests/ -v

# Com coverage
pytest tests/ -v --cov=app --cov-report=html
```

---

## 📁 Estrutura do Projeto

```
barbell-path-tracker/
├── app/
│   ├── main.py          # FastAPI — rotas e endpoints
│   ├── models.py        # Modelos Pydantic (request/response)
│   ├── tracker.py       # Lógica de tracking (CSRT + refinement)
│   ├── pose.py          # MediaPipe pose estimation
│   ├── detection.py     # Deteção de disco (Hough circles)
│   ├── renderer.py      # Renderização de overlays
│   ├── processing.py    # Pipeline de processamento de vídeo
│   └── video_io.py      # Utilitários de I/O de vídeo
├── docs/
│   ├── API_DOCUMENTATION.md    # Documentação completa com exemplos
│   ├── 3D_SKELETON_GUIDE.md    # Guia de renderização 3D
│   └── API_VIDEO_LIMITS.md     # Limites detalhados
├── tests/
├── MOBILE_INTEGRATION_GUIDE.md # Guia rápido para equipa mobile
├── Dockerfile
├── docker-compose.yml
├── railway.toml
└── requirements.txt
```

---

## 🏗️ Como Funciona

1. **Upload** — Vídeo enviado via `multipart/form-data`
2. **Validação** — Formato, tamanho e duração verificados
3. **Tracking** *(só `/analyze/full`)* — CSRT tracker bidirecional + refinamento com Hough circles
4. **Pose Estimation** — MediaPipe detecta 33 landmarks por frame
5. **Rendering** — OpenCV desenha esqueleto + ângulos + path da barra + watermark
6. **Output** — Vídeo processado guardado; URL devolvida na resposta
7. **Limpeza** — Ficheiros antigos eliminados automaticamente em background

---

## 📱 Integração Mobile

Ver [MOBILE_INTEGRATION_GUIDE.md](./MOBILE_INTEGRATION_GUIDE.md) para exemplos completos em:
- Swift (iOS / URLSession)
- Kotlin (Android / OkHttp)
- React Native / JavaScript
- Flutter / Dart

---

## 📄 Licença

MIT License
