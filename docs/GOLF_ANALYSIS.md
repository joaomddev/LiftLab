# ⛳ Golf Swing Analysis — Documentação

> **Adicionado na versão:** 2.4.0  
> **Endpoint:** `POST /analyze/golf/url`  
> **Motor:** MediaPipe Pose + algoritmo proprietário de deteção de fases  
> **Swagger UI:** [/docs](https://barbell-path-tracker-production.up.railway.app/docs)

---

## 📑 Índice

1. [Visão Geral](#visão-geral)
2. [Como Funciona (Arquitetura)](#como-funciona-arquitetura)
3. [Endpoint — POST /analyze/golf/url](#endpoint--post-analyzegolfurl)
4. [Parâmetros do Request](#parâmetros-do-request)
5. [Resposta — GolfAnalysisResponse](#resposta--golfanalysisresponse)
6. [Fases do Swing](#fases-do-swing)
7. [Ângulos Medidos](#ângulos-medidos)
8. [Métricas Calculadas](#métricas-calculadas)
9. [Overlays Visuais no Vídeo](#overlays-visuais-no-vídeo)
10. [Fluxo de Integração (Frontend)](#fluxo-de-integração-frontend)
11. [Exemplos](#exemplos)
12. [FAQ](#faq)

---

## Visão Geral

O endpoint de **Golf Swing Analysis** processa um vídeo de um swing de golf e retorna:

| Funcionalidade | Descrição |
|---|---|
| ⛳ **Deteção de fases** | Identifica automaticamente 7 fases do swing (address → finish) |
| 📐 **Ângulos-chave** | Mede ângulos da coluna, joelho, ombro, anca e braço em posições críticas |
| ⏱️ **Tempo e ritmo** | Calcula o rácio backswing:downswing (ideal ~3:1) |
| 🎯 **Equilíbrio** | Score de estabilidade baseado no movimento do centro da anca |
| ✋ **Consistência da mão** | Avalia a suavidade do caminho das mãos |
| 🦴 **Dados 3D** | Skeleton frames para renderização 3D no frontend |
| 🧠 **Análise AI** | (Opcional) Coaching inteligente via GPT |

---

## Como Funciona (Arquitetura)

O processamento é feito em **duas passagens** sobre o vídeo:

```
┌─────────────────────────────────────────────────────────┐
│                    PASS 1 — Recolha                     │
│                                                         │
│  Para cada frame:                                       │
│  ├─ MediaPipe Pose estimation (33 landmarks)            │
│  ├─ Posição do pulso (lead hand) → wrist_positions[]    │
│  ├─ Centro da anca → hip_center_positions[]             │
│  ├─ Ângulos articulares (cotovelo, joelho, costas)      │
│  └─ Dados 3D do esqueleto → skeleton_frames[]           │
│                                                         │
│  Após todos os frames:                                  │
│  ├─ _detect_swing_phases()  → 7 fases do swing          │
│  ├─ _measure_swing_angles() → ângulos nas fases-chave   │
│  └─ _compute_golf_metrics() → tempo, equilíbrio, etc.   │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                    PASS 2 — Rendering                   │
│                                                         │
│  Para cada frame:                                       │
│  ├─ Desenha esqueleto corporal (se show_body=true)      │
│  ├─ Desenha hand trail dourado (arco do pulso)          │
│  ├─ Desenha label da fase atual (ex: "BACKSWING")       │
│  └─ Adiciona watermark "Athlifyr"                       │
│                                                         │
│  Finalmente:                                            │
│  └─ Re-encode para H.264 (compatibilidade mobile/web)   │
└─────────────────────────────────────────────────────────┘
```

### Diagrama de Fluxo Completo (Endpoint)

```
Frontend (Vercel)                      Railway API
     │                                      │
     │  1. Upload vídeo para B2             │
     │     (presigned PUT URL)              │
     │                                      │
     │  2. POST /analyze/golf/url  ────────▶│
     │     { video_url, show_angles, ... }  │
     │                                      │
     │                               3. Download do B2
     │                               4. Trim / Transcode
     │                               5. Validate duração
     │                               6. PASS 1 — MediaPipe
     │                               7. Deteção de fases
     │                               8. Medição de ângulos
     │                               9. Cálculo de métricas
     │                              10. PASS 2 — Render vídeo
     │                              11. Upload resultado p/ B2
     │                              12. Delete input do B2
     │                                      │
     │  ◀──────── GolfAnalysisResponse ─────│
     │   { phases, swing_angles, metrics,   │
     │     skeleton_frames, video_url, ... } │
```

---

## Endpoint — POST /analyze/golf/url

```
POST /analyze/golf/url
Content-Type: application/json
```

### Parâmetros do Request

| Campo              | Tipo     | Default      | Obrigatório | Descrição |
|---|---|---|---|---|
| `video_url`        | `string` | —            | ✅ | Presigned download URL (Backblaze B2) |
| `content_type`     | `string` | `"video/mp4"`| ❌ | MIME type do vídeo (`video/mp4`, `video/quicktime`, `video/webm`, etc.) |
| `show_angles`      | `bool`   | `true`       | ❌ | Mostrar ângulos articulares no vídeo de output |
| `show_body`        | `bool`   | `true`       | ❌ | Desenhar esqueleto corporal. `false` = apenas hand trail |
| `max_duration_sec` | `float`  | `30`         | ❌ | Duração máxima a processar (max 31s) |
| `enable_ai`        | `bool`   | `false`      | ❌ | Activar análise AI com GPT |
| `language`         | `string` | `"en"`       | ❌ | Língua da análise AI (`pt`, `en`, `es`, `fr`, `de`, `it`) |
| `trim_start_sec`   | `float`  | `null`       | ❌ | Início do corte (segundos). Ambos trim_start e trim_end devem ser fornecidos. |
| `trim_end_sec`     | `float`  | `null`       | ❌ | Fim do corte (segundos) |
| `result_upload_url` | `string` | `null`      | ❌ | Presigned PUT URL para upload do vídeo processado de volta para B2 |

### Content Types Suportados

| MIME Type | Extensão | Notas |
|---|---|---|
| `video/mp4` | `.mp4` | ✅ Recomendado |
| `video/quicktime` | `.mov` | Transcodificado automaticamente para H.264 |
| `video/webm` | `.webm` | Transcodificado automaticamente para H.264 |
| `video/x-msvideo` | `.avi` | Transcodificado automaticamente para H.264 |
| `video/x-matroska` | `.mkv` | Transcodificado automaticamente para H.264 |

---

## Resposta — GolfAnalysisResponse

```json
{
  "success": true,
  "message": "Golf swing analysis complete! Swing detected ✓, Pose: 97.5%",
  "video_url": "https://s3.eu-central-003.backblazeb2.com/athlifyr/results/golf_abc123.mp4",
  "video_uploaded_to_b2": true,

  "swing_detected": true,

  "phases": [
    { "name": "address",        "start_frame": 0,   "end_frame": 12,  "duration_ms": 400.0 },
    { "name": "backswing",      "start_frame": 13,  "end_frame": 42,  "duration_ms": 1000.0 },
    { "name": "top",            "start_frame": 42,  "end_frame": 42,  "duration_ms": 33.3 },
    { "name": "downswing",      "start_frame": 43,  "end_frame": 52,  "duration_ms": 300.0 },
    { "name": "impact",         "start_frame": 52,  "end_frame": 52,  "duration_ms": 33.3 },
    { "name": "follow_through", "start_frame": 53,  "end_frame": 68,  "duration_ms": 533.3 },
    { "name": "finish",         "start_frame": 68,  "end_frame": 89,  "duration_ms": 700.0 }
  ],

  "swing_angles": {
    "spine_angle_address": 155.3,
    "knee_flex_address": 162.4,
    "shoulder_turn_top": 87.2,
    "hip_turn_top": 42.5,
    "left_arm_angle_top": 172.8,
    "spine_angle_impact": 148.7,
    "hip_turn_impact": 38.1,
    "x_factor": 44.7
  },

  "swing_metrics": {
    "tempo_ratio": 3.33,
    "backswing_duration_ms": 1000.0,
    "downswing_duration_ms": 300.0,
    "total_swing_duration_ms": 3000.0,
    "balance_score": 8.2,
    "hand_path_consistency": 7.5
  },

  "frames_processed": 90,
  "frames_with_pose": 88,
  "pose_detection_rate": 97.8,
  "duration_sec": 3.0,

  "average_angles": {
    "left_elbow": 155.2,
    "right_elbow": 148.3,
    "left_knee": 165.1,
    "right_knee": 163.8,
    "back_angle": 162.5
  },

  "skeleton_frames": [
    {
      "landmarks": [
        { "name": "left_shoulder", "x": 0.45, "y": 0.35, "z": -0.12, "visibility": 0.98 }
      ],
      "bones": [
        { "from": "left_shoulder", "to": "left_elbow" }
      ],
      "frame_width": 1080,
      "frame_height": 1920
    }
  ],

  "ai_analysis": null,
  "error": null
}
```

---

## Fases do Swing

O algoritmo deteta **7 fases** automaticamente a partir da posição vertical do pulso (lead hand):

```
                        ● TOP
                       / \
                      /   \
        BACKSWING    /     \   DOWNSWING
                    /       \
                   /         \
  ADDRESS ●───────            ────● IMPACT
                                   \
                                    \  FOLLOW-THROUGH
                                     \
                                      ● FINISH
```

### Como são detetadas

| Fase | Deteção | Descrição |
|---|---|---|
| **Address** | Frames iniciais estáveis | Posição parada antes do movimento. Detectado quando o pulso se mantém perto da posição inicial. |
| **Backswing** | Pulso sobe (Y diminui) | Movimento ascendente do pulso desde o address até ao topo. |
| **Top** | Ponto mais alto (Y mínimo) | Frame onde o pulso atinge a posição mais alta — ponto de inversão do swing. |
| **Downswing** | Pulso desce rapidamente | Descida acelerada do pulso do topo até ao impacto. |
| **Impact** | Ponto mais baixo pós-top (Y máximo) | Frame onde o pulso regressa à altura mais baixa — momento de contacto com a bola. |
| **Follow-through** | Pulso sobe após impacto | Continuação natural do movimento depois do impacto (~0.5s). |
| **Finish** | Frames finais | Posição final de equilíbrio do golfista. |

### Algoritmo de Suavização

1. Posições Y do pulso são suavizadas com **moving average** (janela de ~100ms)
2. O frame com **Y mínimo** é marcado como `top`
3. O frame com **Y máximo** após o top é marcado como `impact`
4. As restantes fases são derivadas por proporção temporal

### Critérios de Swing Detetado

- `swing_detected = true` quando são detetadas **≥ 3 fases**
- Se o vídeo não contém um swing reconhecível, `swing_detected = false` e `phases = []`
- Mínimo de **10 frames** com dados de pulso para tentar deteção

---

## Ângulos Medidos

Os ângulos são medidos em **posições críticas** do swing usando landmarks do MediaPipe:

### No Address (Posição Inicial)

| Ângulo | Articulações | Descrição | Valores Típicos |
|---|---|---|---|
| `spine_angle_address` | Ombro → Anca → Joelho | Inclinação da coluna ao endereçar a bola | 145°–165° |
| `knee_flex_address` | Anca → Joelho → Tornozelo | Flexão do joelho na posição inicial | 155°–175° |

### No Top of Backswing

| Ângulo | Articulações | Descrição | Valores Típicos |
|---|---|---|---|
| `shoulder_turn_top` | Ombro L ↔ Ombro R (rotação) | Rotação dos ombros no topo do backswing | 80°–100° |
| `hip_turn_top` | Anca L ↔ Anca R (rotação) | Rotação da anca no topo do backswing | 35°–55° |
| `left_arm_angle_top` | Ombro → Cotovelo → Pulso (esq.) | Extensão do braço lead no topo (180° = recto) | 160°–180° |
| `x_factor` | `shoulder_turn_top - hip_turn_top` | Diferencial ombro-anca — indicador de potência | 35°–55° |

### No Impact

| Ângulo | Articulações | Descrição | Valores Típicos |
|---|---|---|---|
| `spine_angle_impact` | Ombro → Anca → Joelho | Inclinação da coluna no impacto | 140°–160° |
| `hip_turn_impact` | Anca L ↔ Anca R (rotação) | Rotação da anca no impacto | 30°–50° |

### Método de Cálculo da Rotação

A rotação de ombros e anca é estimada comparando a **distância horizontal** entre landmarks esquerdo e direito:

```
Rotação = arccos( distância_no_frame / distância_no_address )
```

- No address (de frente), a distância é máxima
- No top (de lado), a distância diminui → ângulo de rotação maior
- Requer visibilidade > 0.3 nos landmarks

---

## Métricas Calculadas

### Tempo Ratio (Rácio de Tempo)

```
tempo_ratio = backswing_duration_ms / downswing_duration_ms
```

| Rácio | Classificação | Descrição |
|---|---|---|
| 2.5–3.5 | ✅ Ideal | Profissional. Backswing controlado, downswing explosivo |
| 2.0–2.5 | ⚠️ Rápido | Backswing pode ser apressado |
| 3.5–5.0 | ⚠️ Lento | Downswing pode perder timing |
| < 2.0 | ❌ Muito rápido | Provavelmente sem controlo no backswing |
| > 5.0 | ❌ Muito lento | Perda de fluidez no swing |

### Balance Score (Equilíbrio)

Mede a estabilidade lateral do centro da anca durante o swing:

```
balance = 10 - (std_dev_hip_x - 5) × (10/45)
```

| Score | Classificação |
|---|---|
| 8–10 | ✅ Excelente estabilidade |
| 6–8 | ⚠️ Aceitável |
| < 6 | ❌ Instável — possível sway lateral excessivo |

### Hand Path Consistency (Consistência do Caminho da Mão)

Avalia a suavidade do caminho do pulso usando o **coeficiente de variação** do movimento frame-a-frame:

```
CV = std_dev(distâncias) / mean(distâncias)
consistency = 10 - (CV - 0.3) × (10/1.2)
```

| Score | Classificação |
|---|---|
| 8–10 | ✅ Caminho suave e consistente |
| 6–8 | ⚠️ Ligeiras irregularidades |
| < 6 | ❌ Caminho errático — possível casting ou over-the-top |

---

## Overlays Visuais no Vídeo

O vídeo processado inclui os seguintes elementos visuais:

### 1. Hand Trail (Arco Dourado)

- **Cor:** Dourado Athlifyr `BGR(35, 165, 225)` — `RGB(225, 165, 35)`
- **Glow:** Sombra mais escura `BGR(30, 75, 130)` por trás (5px)
- **Linha principal:** 2px com anti-aliasing
- **Ponto atual:** Círculo branco (8px) com centro dourado (5px)
- **Trail length:** Últimos 60 frames (~2s a 30fps)

### 2. Phase Label

- **Posição:** Canto superior esquerdo (20px, 50px)
- **Fundo:** Rectângulo preto sólido
- **Texto:** Amarelo `BGR(0, 255, 255)` — `RGB(255, 255, 0)`
- **Font:** `FONT_HERSHEY_SIMPLEX`, escala 1.0
- **Conteúdo:** Nome da fase em maiúsculas (ex: `BACKSWING`, `FOLLOW THROUGH`)

### 3. Body Skeleton (Opcional)

- Mesmo esqueleto verde néon dos outros endpoints
- Controlado por `show_body` (default: `true`)
- Inclui ângulos articulares se `show_angles = true`

### 4. Watermark

- "Athlifyr" no canto inferior do vídeo
- Sempre presente (não desligável)

---

## Fluxo de Integração (Frontend)

### TypeScript / Next.js

```typescript
interface GolfAnalysisRequest {
  video_url: string;
  content_type: string;
  show_angles?: boolean;
  show_body?: boolean;
  max_duration_sec?: number;
  enable_ai?: boolean;
  language?: string;
  trim_start_sec?: number;
  trim_end_sec?: number;
  result_upload_url?: string;
}

interface GolfSwingPhase {
  name: string;
  start_frame: number;
  end_frame: number;
  duration_ms: number;
}

interface GolfSwingAngles {
  spine_angle_address?: number;
  knee_flex_address?: number;
  shoulder_turn_top?: number;
  hip_turn_top?: number;
  left_arm_angle_top?: number;
  spine_angle_impact?: number;
  hip_turn_impact?: number;
  x_factor?: number;
}

interface GolfSwingMetrics {
  tempo_ratio?: number;
  backswing_duration_ms?: number;
  downswing_duration_ms?: number;
  total_swing_duration_ms?: number;
  balance_score?: number;
  hand_path_consistency?: number;
}

interface GolfAnalysisResponse {
  success: boolean;
  message: string;
  video_url?: string;
  video_uploaded_to_b2?: boolean;
  swing_detected: boolean;
  phases: GolfSwingPhase[];
  swing_angles?: GolfSwingAngles;
  swing_metrics?: GolfSwingMetrics;
  frames_processed: number;
  frames_with_pose: number;
  pose_detection_rate: number;
  duration_sec: number;
  average_angles?: Record<string, number>;
  skeleton_frames: any[];
  ai_analysis?: any;
  error?: string;
}

// Exemplo de chamada
async function analyzeGolfSwing(videoUrl: string, resultUploadUrl?: string) {
  const response = await fetch(
    'https://barbell-path-tracker-production.up.railway.app/analyze/golf/url',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        video_url: videoUrl,
        content_type: 'video/mp4',
        show_angles: true,
        show_body: true,
        max_duration_sec: 30,
        enable_ai: false,
        language: 'pt',
        result_upload_url: resultUploadUrl ?? null,
      }),
    }
  );

  const data: GolfAnalysisResponse = await response.json();

  if (data.success && data.swing_detected) {
    console.log(`Tempo ratio: ${data.swing_metrics?.tempo_ratio}`);
    console.log(`X-Factor: ${data.swing_angles?.x_factor}°`);
    console.log(`Fases: ${data.phases.map(p => p.name).join(' → ')}`);
  }

  return data;
}
```

### cURL

```bash
curl -X POST \
  https://barbell-path-tracker-production.up.railway.app/analyze/golf/url \
  -H "Content-Type: application/json" \
  -d '{
    "video_url": "https://s3.eu-central-003.backblazeb2.com/athlifyr/uploads/user123/swing.mp4?...",
    "content_type": "video/mp4",
    "show_angles": true,
    "show_body": true,
    "max_duration_sec": 30,
    "enable_ai": false,
    "language": "pt",
    "result_upload_url": null
  }'
```

### Com Trim (Cortar vídeo antes de processar)

```bash
curl -X POST \
  https://barbell-path-tracker-production.up.railway.app/analyze/golf/url \
  -H "Content-Type: application/json" \
  -d '{
    "video_url": "https://s3.eu-central-003.backblazeb2.com/athlifyr/uploads/user123/swing.mp4?...",
    "content_type": "video/mp4",
    "show_angles": true,
    "show_body": true,
    "max_duration_sec": 30,
    "enable_ai": true,
    "language": "pt",
    "trim_start_sec": 2.0,
    "trim_end_sec": 8.0,
    "result_upload_url": "https://s3.eu-central-003.backblazeb2.com/athlifyr/results/swing_result.mp4?..."
  }'
```

---

## Exemplos

### Exemplo: Interpretar Fases no Frontend

```typescript
function getPhaseAtTime(phases: GolfSwingPhase[], frameIndex: number): string | null {
  for (const phase of phases) {
    if (frameIndex >= phase.start_frame && frameIndex <= phase.end_frame) {
      return phase.name;
    }
  }
  return null;
}

// Mostrar timeline do swing
function renderSwingTimeline(phases: GolfSwingPhase[]) {
  const colors: Record<string, string> = {
    address: '#888888',
    backswing: '#3498db',
    top: '#e74c3c',
    downswing: '#e67e22',
    impact: '#f39c12',
    follow_through: '#2ecc71',
    finish: '#9b59b6',
  };

  return phases.map(phase => ({
    label: phase.name.replace('_', ' ').toUpperCase(),
    color: colors[phase.name] ?? '#ccc',
    widthPercent: phase.duration_ms / phases.reduce((s, p) => s + p.duration_ms, 0) * 100,
  }));
}
```

### Exemplo: Avaliar Qualidade do Swing

```typescript
function evaluateSwing(response: GolfAnalysisResponse): string[] {
  const feedback: string[] = [];

  if (!response.swing_detected) {
    return ['⚠️ Swing não detetado. Certifica-te que o vídeo mostra um swing completo.'];
  }

  // Tempo
  const tempo = response.swing_metrics?.tempo_ratio;
  if (tempo) {
    if (tempo >= 2.5 && tempo <= 3.5) {
      feedback.push(`✅ Tempo excelente (${tempo}:1) — ritmo profissional`);
    } else if (tempo < 2.0) {
      feedback.push(`❌ Tempo muito rápido (${tempo}:1) — abranda o backswing`);
    } else if (tempo > 5.0) {
      feedback.push(`❌ Tempo muito lento (${tempo}:1) — mais fluidez no downswing`);
    } else {
      feedback.push(`⚠️ Tempo aceitável (${tempo}:1) — ideal é ~3:1`);
    }
  }

  // X-Factor
  const xFactor = response.swing_angles?.x_factor;
  if (xFactor) {
    if (xFactor >= 35 && xFactor <= 55) {
      feedback.push(`✅ X-Factor excelente (${xFactor}°) — boa separação ombro-anca`);
    } else if (xFactor < 25) {
      feedback.push(`❌ X-Factor baixo (${xFactor}°) — falta rotação dos ombros`);
    } else {
      feedback.push(`⚠️ X-Factor: ${xFactor}° — ideal é 35°–55°`);
    }
  }

  // Lead arm
  const leadArm = response.swing_angles?.left_arm_angle_top;
  if (leadArm) {
    if (leadArm >= 170) {
      feedback.push(`✅ Braço lead recto no topo (${leadArm}°) — boa extensão`);
    } else if (leadArm < 150) {
      feedback.push(`❌ Braço lead dobrado no topo (${leadArm}°) — manter mais recto`);
    }
  }

  // Balance
  const balance = response.swing_metrics?.balance_score;
  if (balance) {
    if (balance >= 8) {
      feedback.push(`✅ Equilíbrio excelente (${balance}/10)`);
    } else if (balance < 6) {
      feedback.push(`❌ Equilíbrio fraco (${balance}/10) — possível sway lateral`);
    }
  }

  return feedback;
}
```

---

## FAQ

### Que tipo de vídeo devo enviar?

- **Ângulo:** De frente ou de trás (face-on) funciona, mas **de lado (down-the-line)** é ideal
- **Duração:** 3–10 segundos (máximo 30s)
- **Resolução:** Mínimo 480p, recomendado 720p+
- **Iluminação:** Boa iluminação, corpo inteiro visível
- **Formato:** MP4 (H.264) recomendado; MOV, WebM, AVI também aceites

### E se o swing não for detetado?

- `swing_detected = false` — o vídeo pode não conter um swing completo
- As métricas e ângulos de swing serão `null`
- O esqueleto e ângulos articulares standard são retornados normalmente
- O vídeo processado ainda terá o skeleton overlay

### Posso desligar o esqueleto e ver só o hand trail?

Sim! Envia `"show_body": false`. O vídeo mostrará apenas:
- Arco dourado do caminho da mão
- Label da fase do swing
- Watermark

### Qual a diferença entre os ângulos normais e os `swing_angles`?

| Campo | O que é |
|---|---|
| `average_angles` | Média dos ângulos articulares standard (cotovelo, joelho, costas) ao longo de **todo** o vídeo |
| `swing_angles` | Ângulos **específicos do golf** medidos em **posições críticas** (address, top, impact) |

### Como funciona a análise AI no golf?

Quando `enable_ai = true`, os dados de pose + ângulos + fases são enviados ao GPT que gera:
- Identificação do tipo de swing
- Score de forma (0–10)
- Pontos fortes e áreas de melhoria
- Alertas de segurança (ex: hyper-extensão do joelho)
- Coaching personalizado na língua escolhida

### Qual o tempo de processamento?

| Duração do Vídeo | Tempo Estimado |
|---|---|
| 3s | ~5–10s |
| 10s | ~15–25s |
| 30s | ~40–60s |

O timeout máximo é configurado no servidor. Se exceder, retorna HTTP 504.

### Posso usar com vídeos de driving range?

Sim! O algoritmo funciona em qualquer cenário desde que:
- O corpo inteiro do golfista seja visível
- Exista um swing completo (address → finish)
- A câmara esteja relativamente estável

---

## Códigos de Erro

| Código | Descrição |
|---|---|
| 400 | Vídeo inválido (duração, formato, corrompido) |
| 400 | Parâmetros inválidos (trim_start sem trim_end, content_type não suportado) |
| 500 | Erro interno de processamento |
| 504 | Timeout — vídeo demasiado longo ou servidor sobrecarregado |

---

## Comparação com Outros Endpoints

| Feature | `/analyze/full` | `/analyze/body` | `/analyze/golf/url` |
|---|---|---|---|
| Tracking de barra | ✅ | ❌ | ❌ |
| Pose estimation | ✅ | ✅ | ✅ |
| Esqueleto 3D | ✅ | ✅ | ✅ |
| Fases do movimento | ❌ | ❌ | ✅ (7 fases) |
| Ângulos de swing | ❌ | ❌ | ✅ |
| Métricas de tempo | ❌ | ❌ | ✅ |
| Hand trail | ❌ | ❌ | ✅ |
| Análise AI | ✅ | ✅ | ✅ |
| Input | File / URL | File / URL | URL only |
| Desporto | Musculação | Geral | ⛳ Golf |
