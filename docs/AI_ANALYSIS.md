# 🧠 AI-Powered Exercise Analysis

> **Adicionado na versão:** 2.1.0  
> **Modelo padrão:** `gpt-4o-mini` (configurável via `OPENAI_MODEL`)  
> **Requisito:** Variável de ambiente `OPENAI_API_KEY`

---

## 📑 Índice

1. [O que é](#o-que-é)
2. [Novos Parâmetros nos Endpoints](#novos-parâmetros-nos-endpoints)
3. [Resposta AI — Estrutura](#resposta-ai--estrutura)
4. [Exemplos Completos](#exemplos-completos)
5. [Línguas Suportadas](#línguas-suportadas)
6. [Configuração no Servidor](#configuração-no-servidor)
7. [Custo e Performance](#custo-e-performance)
8. [FAQ](#faq)

---

## O que é

A **análise AI** usa o OpenAI GPT para analisar os dados de pose (ângulos das articulações + landmarks) extraídos pelo MediaPipe e fornecer:

| Funcionalidade | Descrição |
|---|---|
| 🏋️ **Identificação do exercício** | Detecta automaticamente qual exercício está a ser feito |
| 🔢 **Contagem de reps** | Conta repetições com frames de início/fim |
| ⏱️ **Fases do movimento** | Identifica fase excêntrica e concêntrica por rep |
| ⭐ **Score de forma** | Nota de 0-10 por rep e global |
| 💪 **Pontos fortes** | O que o atleta faz bem |
| 📈 **Melhorias** | O que pode melhorar, com referência a ângulos concretos |
| ⚠️ **Alertas de segurança** | Posições perigosas ou padrões de risco |

---

## Novos Parâmetros nos Endpoints

Ambos os endpoints (`/analyze/full` e `/analyze/body`) recebem dois novos parâmetros:

### POST /analyze/full

| Campo              | Tipo   | Default   | Descrição                                                  |
| ------------------ | ------ | --------- | ---------------------------------------------------------- |
| `video`            | File   | —         | ✅ Obrigatório                                              |
| `seed_x`           | float  | —         | ✅ Obrigatório (% da largura, 0-100)                        |
| `seed_y`           | float  | —         | ✅ Obrigatório (% da altura, 0-100)                         |
| `seed_frame`       | int    | `0`       | Frame onde o ponto foi selecionado                          |
| `show_angles`      | bool   | `true`    | Mostrar ângulos no vídeo                                    |
| `max_duration_sec` | float  | `20.0`    | Duração máxima (max 30s)                                    |
| `auto_detect`      | bool   | `true`    | Auto-detectar centro do disco                               |
| **`enable_ai`**    | **bool**   | **`false`**   | **🆕 Activar análise AI (default: desligado)**          |
| **`language`**     | **string** | **`"pt"`**    | **🆕 Língua da resposta AI (`pt`, `en`, `es`, `fr`, `de`, `it`)** |

### POST /analyze/body

| Campo                 | Tipo   | Default   | Descrição                                                  |
| --------------------- | ------ | --------- | ---------------------------------------------------------- |
| `video`               | File   | —         | ✅ Obrigatório                                              |
| `show_angles`         | bool   | `true`    | Mostrar ângulos no vídeo                                    |
| `max_duration_sec`    | float  | `20.0`    | Duração máxima (max 30s)                                    |
| `include_skeleton_3d` | bool   | `false`   | Incluir dados 3D do esqueleto                               |
| **`enable_ai`**       | **bool**   | **`false`**   | **🆕 Activar análise AI (default: desligado)**          |
| **`language`**        | **string** | **`"pt"`**    | **🆕 Língua da resposta AI (`pt`, `en`, `es`, `fr`, `de`, `it`)** |

> ⚡ **Importante:** O default de `enable_ai` é `false`. Se não enviares este parâmetro, a API comporta-se exactamente como antes — sem chamada à OpenAI, sem custo adicional.

---

## Resposta AI — Estrutura

Quando `enable_ai=true`, o campo `ai_analysis` na resposta vem preenchido. Quando `enable_ai=false` (ou omitido), `ai_analysis` é `null`.

### Modelo `AIAnalysis`

```json
{
  "ai_analysis": {
    "exercise": "Agachamento com Barra",
    "exercise_en": "Barbell Back Squat",
    "confidence": 0.95,
    "total_reps": 5,
    "duration_sec": 18.5,
    "tempo_avg_sec": 3.7,
    "overall_score": 7.5,
    "overall_notes": "Boa execução geral com amplitude adequada. O joelho direito tende a colapsar ligeiramente no fundo do movimento.",
    "reps": [
      {
        "rep_number": 1,
        "start_frame": 15,
        "end_frame": 52,
        "phase_eccentric_frames": [15, 33],
        "phase_concentric_frames": [33, 52],
        "min_knee_angle": 78.3,
        "min_hip_angle": 72.1,
        "rom_degrees": 95.2,
        "form_score": 8.0,
        "notes": [
          "Boa profundidade — joelho a 78.3°, abaixo do paralelo",
          "Tronco manteve boa verticalidade"
        ]
      },
      {
        "rep_number": 2,
        "start_frame": 55,
        "end_frame": 98,
        "phase_eccentric_frames": [55, 76],
        "phase_concentric_frames": [76, 98],
        "min_knee_angle": 82.1,
        "min_hip_angle": 75.4,
        "rom_degrees": 91.8,
        "form_score": 7.0,
        "notes": [
          "Ligeira perda de profundidade em relação à 1ª rep",
          "Joelho direito colapsou 5° para dentro na subida"
        ]
      }
    ],
    "strengths": [
      "Amplitude de movimento consistente em todas as reps",
      "Bom controlo da fase excêntrica (descida controlada)",
      "Tronco mantém verticalidade adequada"
    ],
    "improvements": [
      "Evitar valgus do joelho direito — focar em empurrar joelhos para fora na subida",
      "Manter o core mais contraído nas últimas reps — ângulo da anca caiu de 72° para 68°",
      "Trabalhar mobilidade de tornozelo para melhorar a posição no fundo"
    ],
    "safety_flags": [
      "⚠️ Valgus do joelho direito detectado nas reps 2 e 4 — risco de lesão no ligamento"
    ]
  }
}
```

### Modelo `RepAnalysis` (cada rep individual)

| Campo                     | Tipo           | Descrição                                              |
| ------------------------- | -------------- | ------------------------------------------------------ |
| `rep_number`              | int            | Número da rep (1-based)                                |
| `start_frame`             | int \| null    | Frame onde a rep começa                                |
| `end_frame`               | int \| null    | Frame onde a rep termina                               |
| `phase_eccentric_frames`  | [int, int] \| null | Frames [início, fim] da fase excêntrica           |
| `phase_concentric_frames` | [int, int] \| null | Frames [início, fim] da fase concêntrica          |
| `min_knee_angle`          | float \| null  | Ângulo mínimo do joelho (graus)                        |
| `min_hip_angle`           | float \| null  | Ângulo mínimo da anca (graus)                          |
| `rom_degrees`             | float \| null  | Amplitude de movimento da articulação principal (graus) |
| `form_score`              | float \| null  | Score de forma da rep (0-10)                           |
| `notes`                   | string[]       | Feedback específico para esta rep                      |

### Modelo `AIAnalysis` (análise global)

| Campo           | Tipo           | Descrição                                         |
| --------------- | -------------- | ------------------------------------------------- |
| `exercise`      | string \| null | Nome do exercício (na língua pedida)               |
| `exercise_en`   | string \| null | Nome do exercício em inglês (sempre inglês)        |
| `confidence`    | float \| null  | Confiança na classificação (0.0-1.0)              |
| `total_reps`    | int \| null    | Total de repetições contadas                      |
| `duration_sec`  | float \| null  | Duração do exercício em segundos                  |
| `tempo_avg_sec` | float \| null  | Tempo médio por rep em segundos                   |
| `overall_score` | float \| null  | Score global de forma (0-10)                      |
| `overall_notes` | string \| null | Avaliação geral (na língua pedida)                |
| `reps`          | RepAnalysis[]  | Análise detalhada de cada rep                     |
| `strengths`     | string[]       | Pontos fortes do atleta                           |
| `improvements`  | string[]       | Pontos a melhorar                                 |
| `safety_flags`  | string[]       | Alertas de segurança                              |

---

## Exemplos Completos

### cURL — Análise completa com AI em inglês

```bash
curl -X POST https://barbell-path-tracker-production.up.railway.app/analyze/full \
  -F "video=@squat.mp4" \
  -F "seed_x=50" \
  -F "seed_y=60" \
  -F "enable_ai=true" \
  -F "language=en"
```

### cURL — Análise corporal com AI em português (default)

```bash
curl -X POST https://barbell-path-tracker-production.up.railway.app/analyze/body \
  -F "video=@deadlift.mp4" \
  -F "enable_ai=true"
```

### cURL — Sem AI (comportamento anterior, default)

```bash
curl -X POST https://barbell-path-tracker-production.up.railway.app/analyze/body \
  -F "video=@stretch.mp4"
```

> `ai_analysis` será `null` na resposta.

### Swift (iOS)

```swift
let url = URL(string: "https://barbell-path-tracker-production.up.railway.app/analyze/body")!
var request = URLRequest(url: url)
request.httpMethod = "POST"

let boundary = UUID().uuidString
request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

var body = Data()

// Video file
body.append("--\(boundary)\r\n".data(using: .utf8)!)
body.append("Content-Disposition: form-data; name=\"video\"; filename=\"video.mp4\"\r\n".data(using: .utf8)!)
body.append("Content-Type: video/mp4\r\n\r\n".data(using: .utf8)!)
body.append(videoData)
body.append("\r\n".data(using: .utf8)!)

// Enable AI
body.append("--\(boundary)\r\n".data(using: .utf8)!)
body.append("Content-Disposition: form-data; name=\"enable_ai\"\r\n\r\n".data(using: .utf8)!)
body.append("true\r\n".data(using: .utf8)!)

// Language
body.append("--\(boundary)\r\n".data(using: .utf8)!)
body.append("Content-Disposition: form-data; name=\"language\"\r\n\r\n".data(using: .utf8)!)
body.append("pt\r\n".data(using: .utf8)!)

body.append("--\(boundary)--\r\n".data(using: .utf8)!)
request.httpBody = body

let (data, _) = try await URLSession.shared.data(for: request)
let response = try JSONDecoder().decode(BodyAnalysisResponse.self, from: data)

if let ai = response.aiAnalysis {
    print("Exercício: \(ai.exercise ?? "?")")
    print("Reps: \(ai.totalReps ?? 0)")
    print("Score: \(ai.overallScore ?? 0)/10")
    
    for rep in ai.reps {
        print("Rep \(rep.repNumber): \(rep.formScore ?? 0)/10")
        for note in rep.notes {
            print("  → \(note)")
        }
    }
    
    print("⚠️ Safety: \(ai.safetyFlags)")
}
```

### TypeScript / JavaScript

```typescript
const formData = new FormData();
formData.append('video', videoFile);
formData.append('enable_ai', 'true');
formData.append('language', 'en');  // English coaching feedback

const response = await fetch(
  'https://barbell-path-tracker-production.up.railway.app/analyze/body',
  { method: 'POST', body: formData }
);
const data = await response.json();

if (data.ai_analysis) {
  const ai = data.ai_analysis;
  
  console.log(`Exercise: ${ai.exercise_en} (${ai.confidence * 100}% sure)`);
  console.log(`Reps: ${ai.total_reps} | Score: ${ai.overall_score}/10`);
  console.log(`Tempo: ${ai.tempo_avg_sec}s per rep`);
  
  // Per-rep feedback
  ai.reps.forEach(rep => {
    console.log(`\nRep ${rep.rep_number}: ${rep.form_score}/10`);
    console.log(`  ROM: ${rep.rom_degrees}°`);
    rep.notes.forEach(note => console.log(`  → ${note}`));
  });
  
  // Coaching
  console.log('\n💪 Strengths:', ai.strengths);
  console.log('📈 Improvements:', ai.improvements);
  console.log('⚠️ Safety:', ai.safety_flags);
} else {
  console.log('AI analysis not requested or unavailable');
}
```

### Kotlin (Android)

```kotlin
val requestBody = MultipartBody.Builder()
    .setType(MultipartBody.FORM)
    .addFormDataPart("video", "video.mp4", videoFile.asRequestBody("video/mp4".toMediaType()))
    .addFormDataPart("enable_ai", "true")
    .addFormDataPart("language", "pt")
    .build()

val request = Request.Builder()
    .url("https://barbell-path-tracker-production.up.railway.app/analyze/body")
    .post(requestBody)
    .build()

val response = client.newCall(request).execute()
val json = JSONObject(response.body!!.string())

val ai = json.optJSONObject("ai_analysis")
if (ai != null) {
    val exercise = ai.optString("exercise", "Desconhecido")
    val score = ai.optDouble("overall_score", 0.0)
    val reps = ai.optInt("total_reps", 0)
    
    Log.d("AI", "Exercício: $exercise | $reps reps | Score: $score/10")
}
```

---

## Línguas Suportadas

| Código | Língua                 | Exemplo `exercise`         |
| ------ | ---------------------- | -------------------------- |
| `pt`   | Português (Portugal)   | "Agachamento com Barra"    |
| `en`   | English                | "Barbell Back Squat"       |
| `es`   | Español                | "Sentadilla con Barra"     |
| `fr`   | Français               | "Squat avec Barre"         |
| `de`   | Deutsch                | "Kniebeuge mit Langhantel" |
| `it`   | Italiano               | "Squat con Bilanciere"     |

> 💡 O campo `exercise_en` vem **sempre em inglês** independentemente da língua escolhida, para uso programático (ex: mapear ícones, categorias).

Se enviares um código de língua não suportado, o sistema usa `pt` como fallback.

---

## Configuração no Servidor

### Variáveis de Ambiente (Railway)

| Variável         | Obrigatório | Default       | Descrição                              |
| ---------------- | ----------- | ------------- | -------------------------------------- |
| `OPENAI_API_KEY` | Sim*        | `""`          | Chave da API OpenAI                    |
| `OPENAI_MODEL`   | Não         | `gpt-4o-mini` | Modelo GPT a usar                      |

> \* Obrigatório apenas se quiser usar `enable_ai=true`. Sem esta variável, a AI é silenciosamente ignorada e `ai_analysis` vem `null`.

### Modelos Recomendados

| Modelo        | Velocidade | Custo     | Qualidade | Recomendado para         |
| ------------- | ---------- | --------- | --------- | ------------------------ |
| `gpt-4o-mini` | ⚡ Rápido  | 💰 Barato | ⭐⭐⭐⭐     | Produção (default)       |
| `gpt-4o`      | 🐢 Médio   | 💰💰 Médio | ⭐⭐⭐⭐⭐   | Máxima qualidade         |
| `gpt-4-turbo` | 🐢 Médio   | 💰💰💰 Caro | ⭐⭐⭐⭐⭐   | Alternativa de qualidade |

---

## Custo e Performance

### Estimativa de custo por chamada (gpt-4o-mini)

| Métrica                       | Valor típico          |
| ----------------------------- | --------------------- |
| Tokens de input (prompt)      | ~2.000 - 5.000 tokens |
| Tokens de output (resposta)   | ~500 - 1.500 tokens   |
| Custo por chamada             | ~$0.001 - $0.003      |
| Latência adicional            | ~2 - 5 segundos       |

### Comportamento de segurança

- ✅ Se `enable_ai=false` (default) → nenhuma chamada à OpenAI, zero custo
- ✅ Se `OPENAI_API_KEY` não está definida → AI silenciosamente ignorada
- ✅ Se a chamada AI falhar → log de warning, resposta retorna normalmente com `ai_analysis: null`
- ✅ Se o vídeo tem menos de 5 frames com dados de ângulos → AI ignorada (dados insuficientes)
- ✅ A AI nunca bloqueia a resposta principal (tracking + pose funcionam independentemente)

---

## FAQ

### A API demora mais com AI activada?

Sim, tipicamente **+2 a 5 segundos** para a chamada ao GPT. O processamento de vídeo (tracking + pose) mantém-se igual.

### E se não tiver `OPENAI_API_KEY` configurada?

A API funciona normalmente. O campo `ai_analysis` vem `null` e não há erros.

### Posso usar a AI sem o processamento de vídeo?

Não. A AI analisa os dados de ângulos extraídos pelo MediaPipe durante o processamento de vídeo. Precisa do vídeo processado primeiro.

### O `exercise_en` muda com a língua?

Não. O campo `exercise_en` vem **sempre em inglês**, independentemente do parâmetro `language`. Isto permite usar este campo programaticamente (ex: mapear ícones, categorias de exercício).

### A AI funciona com qualquer exercício?

A AI é treinada para reconhecer os exercícios mais comuns de ginásio: Squat, Deadlift, Bench Press, Overhead Press, Clean, Snatch, Lunges, e mais. Para movimentos muito específicos ou pouco comuns, a confiança (`confidence`) será mais baixa e o resultado menos preciso.

### Posso personalizar o feedback?

Actualmente não há parâmetros de personalização para além da língua. O sistema usa um prompt de "elite S&C coach" que dá feedback técnico detalhado com referência a ângulos concretos.

---

## Changelog

### v2.1.0 — AI Analysis

- ✅ Novo módulo `app/ai_analysis.py` com integração OpenAI GPT
- ✅ Novos modelos `AIAnalysis` e `RepAnalysis` em `app/models.py`
- ✅ Parâmetro `enable_ai` (default: `false`) em ambos os endpoints
- ✅ Parâmetro `language` (default: `"pt"`) com suporte para 6 línguas
- ✅ Campo `ai_analysis` nas respostas de `FullAnalysisResponse` e `BodyAnalysisResponse`
- ✅ Prompt dinâmico que adapta a língua de saída
- ✅ `exercise_en` sempre em inglês para uso programático
- ✅ Comportamento non-blocking: se AI falhar, resposta funciona normalmente
- ✅ `openai>=1.30.0` adicionado a `requirements.txt`
