# Athlifyr API — Limites de Vídeo

> **Versão:** 2.0  
> **Actualizado:** 2026-02-20  
> **Aplicável a:** App mobile / web, qualquer cliente que consuma a API

---

## Resumo rápido (TL;DR)

| Regra | Valor |
|---|---|
| Tamanho máximo do ficheiro | **100 MB** |
| Duração máxima — `/analyze/full` | **30 s** (default: 20 s) |
| Duração máxima — `/analyze/body` | **30 s** (default: 20 s) |
| Duração máxima — `/track` | **60 s** (default: 30 s) |
| Formatos aceites | ver tabela abaixo |
| Codec de output | **H.264** (Baseline profile, yuv420p) |

---

## Formatos de vídeo aceites (input)

A validação é feita por extensão **e** por abertura real do ficheiro (OpenCV). Qualquer container suportado pelo ffmpeg instalado no servidor é aceite.

| Extensão | Container | Fonte típica | Codecs suportados |
|---|---|---|---|
| `.mp4`, `.m4v` | MPEG-4 | Android, GoPro, câmeras | H.264, HEVC, MPEG-4 |
| `.mov` | QuickTime | **iPhone / iPad** | H.264, HEVC (H.265) |
| `.avi` | AVI | Windows, câmeras antigas | H.264, XVID, MPEG-4 |
| `.mkv` | Matroska | PC, conversores | qualquer |
| `.webm` | WebM | Browser (MediaRecorder API) | VP8, VP9 |
| `.3gp`, `.3gpp` | 3GPP | Android antigo | H.264, AAC |
| `.ts`, `.mts`, `.m2ts` | MPEG-TS / AVCHD | Câmeras Sony, Panasonic | H.264, MPEG-2 |
| `.flv` | Flash Video | streams, exports antigos | H.264 |

> **Nota:** A extensão não garante compatibilidade — o que importa é o codec dentro do ficheiro. Se o OpenCV não conseguir abrir o vídeo, a API devolve `400 Vídeo inválido`.

### O que **não** é suportado
- `.heic`, `.heif` — são **imagens**, não vídeos
- `.wmv` — codec proprietário Microsoft, sem suporte no Linux
- Vídeos com **DRM** (protecção de cópia)
- AV1 em versões antigas do ffmpeg (raro na prática)

---

## Porquê estes limites?

A API corre em Railway com **1 vCPU partilhada**. Os dois endpoints de análise com pose estimation (MediaPipe) processam cada frame individualmente através de um modelo neural, o que limita o throughput a ~15–25 fps. Vídeos demasiado longos causam:

- **Timeouts** da ligação HTTP (o cliente desiste antes da resposta)
- **OOM** (out of memory) no servidor
- **Fila de espera** para outros utilizadores

---

## Limites por endpoint

### `POST /analyze/full` — Análise completa (barra + pose)
Combina tracking da barra (CSRT) com pose estimation (MediaPipe). É o endpoint mais pesado.

| Parâmetro | Default | Máximo |
|---|---|---|
| `max_duration_sec` | **20 s** | **30 s** |
| Tamanho do ficheiro | — | **100 MB** |

**Tempo de processamento esperado:** 25–50 s para um vídeo de 20 s a 30 fps.

**Recomendação para a app:**
- Mostrar ao utilizador um aviso se o vídeo tiver mais de 20 s
- Oferecer a opção de cortar o vídeo antes de enviar (ex: seleccionar os melhores 15–20 s do lift)
- Mostrar loading state com mensagem tipo *"A analisar o teu lift… (pode demorar até 50 s)"*

---

### `POST /analyze/body` — Análise corporal (apenas pose)
Só pose estimation, sem tracking de barra. Ligeiramente mais rápido que `/analyze/full`.

| Parâmetro | Default | Máximo |
|---|---|---|
| `max_duration_sec` | **20 s** | **30 s** |
| Tamanho do ficheiro | — | **100 MB** |

**Tempo de processamento esperado:** 20–40 s para um vídeo de 20 s a 30 fps.

---

### `POST /track` — Tracking apenas (sem pose)
Só tracking da barra via OpenCV CSRT. Muito mais rápido — sem modelo neural.

| Parâmetro | Default | Máximo |
|---|---|---|
| `max_duration_sec` | **30 s** | **60 s** |
| Tamanho do ficheiro | — | **100 MB** |

**Tempo de processamento esperado:** 15–30 s para um vídeo de 30 s a 30 fps.

---

## Formato do vídeo de output

Todos os vídeos devolvidos pela API estão em:

```
codec:    H.264 (libx264)
profile:  Baseline
level:    3.1
pix_fmt:  yuv420p
movflags: +faststart   ← moov atom no início, play instantâneo
áudio:    sem áudio
```

Isto garante compatibilidade com:
- ✅ iOS / Safari
- ✅ Android / Chrome
- ✅ Windows Media Player
- ✅ Postman preview
- ✅ Qualquer `<video>` tag HTML

---

## Boas práticas para a app

### Antes de enviar o vídeo
1. **Verificar duração** — se > 20 s, pedir ao utilizador para cortar ou avisar que só os primeiros 20 s serão analisados
2. **Verificar tamanho** — se > 100 MB, comprimir antes de enviar (ex: com `ffmpeg` ou biblioteca nativa do SO)
3. **Resolução recomendada** — 720p é suficiente e muito mais rápido que 4K; não há ganho de qualidade de análise acima de 1080p

### Compressão no cliente (recomendado)
Para vídeos gravados directamente da câmara (que chegam facilmente a 200–400 MB), comprimir antes do upload:

```
Resolução alvo:  1280x720 (720p)
Bitrate vídeo:   2–4 Mbps
Codec:           H.264
```

Um vídeo de 20 s a 720p com 3 Mbps = **~7 MB** — muito abaixo do limite de 100 MB.

### Timeout recomendado no cliente
Definir timeout HTTP de **90 s** para os endpoints de análise. Em condições normais o processamento termina em 25–50 s, mas 90 s dá margem para picos de carga no servidor.

```
/analyze/full  → timeout: 90 s
/analyze/body  → timeout: 90 s
/track         → timeout: 60 s
/download/:id  → timeout: 30 s
```

### Tratamento de erros relevantes

| HTTP Status | Mensagem | O que fazer na app |
|---|---|---|
| `400` | `"Ficheiro muito grande. Máximo: 100 MB"` | Mostrar aviso, sugerir compressão |
| `400` | `"Video duration (Xs) exceeds maximum (Ys)"` | Mostrar aviso, sugerir corte |
| `400` | `"Formato não suportado"` | Mostrar formatos aceites |
| `404` | `"Vídeo não encontrado"` | O ficheiro expirou (TTL: 1h), pedir para reprocessar |
| `500` | qualquer | Retry automático 1x, depois mostrar erro genérico |

---

## Ciclo de vida dos ficheiros processados

Os vídeos gerados são **eliminados automaticamente após ~1 minuto**. A app deve:
- Fazer download do vídeo imediatamente após receber o `video_url`
- Guardar localmente no dispositivo — não depender do URL para reprodução posterior
- Não guardar o `video_url` como referência permanente

---

## Contacto técnico

Para dúvidas sobre integração ou limites específicos para casos de uso, falar com a equipa de backend.
