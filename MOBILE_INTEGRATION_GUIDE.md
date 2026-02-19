# 📱 Guia de Integração - Barbell Path Tracker API

## URL Base

```
https://barbell-path-tracker-production.up.railway.app
```

---

## 1️⃣ Verificar se a API está online

```http
GET /health
```

**Resposta:**

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "opencv_version": "4.9.0"
}
```

---

## 2️⃣ 🆕 Deteção Automática da Barra

```http
POST /detect
Content-Type: multipart/form-data
```

Este endpoint deteta automaticamente a posição da barra/disco no vídeo!

### Parâmetros

| Campo         | Tipo           | Descrição                                |
| ------------- | -------------- | ---------------------------------------- |
| `video`       | File           | Ficheiro de vídeo (mp4, mov, avi)        |
| `frame_index` | int (opcional) | Frame específico a analisar              |
| `time_ms`     | int (opcional) | Timestamp em ms (default: meio do vídeo) |

### Resposta:

```json
{
  "success": true,
  "message": "Found 3 potential barbell/plate locations",
  "frame_width": 1920,
  "frame_height": 1080,
  "frame_index": 223,
  "detections": [
    {
      "x": 542,
      "y": 387,
      "bbox": { "x": 490, "y": 335, "width": 104, "height": 104 },
      "confidence": 0.85,
      "label": "plate"
    }
  ],
  "suggested_seed": {
    "x": 542,
    "y": 387,
    "confidence": 0.85
  }
}
```

### Usar os valores detetados:

```javascript
// 1. Primeiro, deteta automaticamente
const detectResponse = await detectBarbell(videoFile);

// 2. Usa as coordenadas sugeridas
const { x: seedX, y: seedY } = detectResponse.suggested_seed;
const seedFrame = detectResponse.frame_index;

// 3. Faz o tracking com esses valores
const trackResponse = await trackBarbell(videoFile, seedX, seedY, seedFrame);
```

---

## 3️⃣ Enviar vídeo para tracking

```http
POST /track
Content-Type: multipart/form-data
```

### Parâmetros obrigatórios

| Campo        | Tipo | Descrição                                                 |
| ------------ | ---- | --------------------------------------------------------- |
| `video`      | File | Ficheiro de vídeo (mp4, mov, avi)                         |
| `seed_x`     | int  | Coordenada X do ponto na barra                            |
| `seed_y`     | int  | Coordenada Y do ponto na barra                            |
| `seed_frame` | int  | Frame onde selecionaste o ponto (usa `0` para o primeiro) |

### Parâmetros opcionais

| Campo              | Default  | Descrição                           |
| ------------------ | -------- | ----------------------------------- |
| `direction`        | `"both"` | `"forward"` ou `"both"`             |
| `overlay`          | `"both"` | `"points"`, `"line"` ou `"both"`    |
| `smoothing`        | `true`   | Suavizar trajetória                 |
| `max_duration_sec` | `120`    | Duração máxima do vídeo em segundos |

---

## 4️⃣ Resposta da API

```json
{
  "success": true,
  "message": "Tracking completed successfully",
  "video_url": "/download/tracked_abc123.mp4",
  "frames": [
    {
      "frame": 0,
      "t_ms": 0.0,
      "x": 300.5,
      "y": 200.3,
      "confidence": 0.8
    }
  ],
  "summary": {
    "total_travel_px": 1863.31,
    "max_vertical_displacement_px": 434.6,
    "max_horizontal_displacement_px": 360.0,
    "tracking_success_rate": 88.3,
    "total_frames": 446,
    "tracked_frames": 394
  },
  "error": null
}
```

---

## 5️⃣ Download do vídeo processado

```http
GET /download/tracked_abc123.mp4
```

Usa o `video_url` da resposta para obter o vídeo com overlay da trajetória.

---

## 📲 Exemplos de Código

### JavaScript / React Native

```javascript
// Função de deteção automática
const detectBarbell = async (videoFile, frameIndex = null) => {
  const formData = new FormData();
  formData.append("video", {
    uri: videoFile.uri,
    type: "video/mp4",
    name: "video.mp4",
  });

  if (frameIndex !== null) {
    formData.append("frame_index", frameIndex.toString());
  }

  const response = await fetch(
    "https://barbell-path-tracker-production.up.railway.app/detect",
    {
      method: "POST",
      body: formData,
      headers: {
        "Content-Type": "multipart/form-data",
      },
    },
  );

  return await response.json();
};

// Função de tracking
const trackBarbell = async (videoFile, seedX, seedY, seedFrame = 0) => {
  const formData = new FormData();
  formData.append("video", {
    uri: videoFile.uri,
    type: "video/mp4",
    name: "video.mp4",
  });
  formData.append("seed_x", seedX.toString());
  formData.append("seed_y", seedY.toString());
  formData.append("seed_frame", seedFrame.toString());

  const response = await fetch(
    "https://barbell-path-tracker-production.up.railway.app/track",
    {
      method: "POST",
      body: formData,
      headers: {
        "Content-Type": "multipart/form-data",
      },
    },
  );

  const result = await response.json();

  if (result.success) {
    const videoUrl = `https://barbell-path-tracker-production.up.railway.app${result.video_url}`;
    return { videoUrl, frames: result.frames, summary: result.summary };
  } else {
    throw new Error(result.error || "Tracking failed");
  }
};

// Fluxo completo com auto-deteção
const processVideoAutomatically = async (videoFile) => {
  // 1. Detetar barra automaticamente
  const detection = await detectBarbell(videoFile);

  if (!detection.suggested_seed) {
    throw new Error("Não foi possível detetar a barra automaticamente");
  }

  // 2. Usar coordenadas detetadas para tracking
  const { x, y } = detection.suggested_seed;
  const result = await trackBarbell(videoFile, x, y, detection.frame_index);

  return result;
};
```

### Swift (iOS)

```swift
func trackBarbell(videoURL: URL, seedX: Int, seedY: Int, seedFrame: Int = 0) async throws -> TrackingResult {
    let url = URL(string: "https://barbell-path-tracker-production.up.railway.app/track")!
    var request = URLRequest(url: url)
    request.httpMethod = "POST"

    let boundary = UUID().uuidString
    request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

    var body = Data()

    // Add video file
    let videoData = try Data(contentsOf: videoURL)
    body.append("--\(boundary)\r\n".data(using: .utf8)!)
    body.append("Content-Disposition: form-data; name=\"video\"; filename=\"video.mp4\"\r\n".data(using: .utf8)!)
    body.append("Content-Type: video/mp4\r\n\r\n".data(using: .utf8)!)
    body.append(videoData)
    body.append("\r\n".data(using: .utf8)!)

    // Add parameters
    for (key, value) in [("seed_x", seedX), ("seed_y", seedY), ("seed_frame", seedFrame)] {
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"\(key)\"\r\n\r\n".data(using: .utf8)!)
        body.append("\(value)\r\n".data(using: .utf8)!)
    }

    body.append("--\(boundary)--\r\n".data(using: .utf8)!)
    request.httpBody = body

    let (data, _) = try await URLSession.shared.data(for: request)
    return try JSONDecoder().decode(TrackingResult.self, from: data)
}
```

### Kotlin (Android)

```kotlin
suspend fun trackBarbell(videoFile: File, seedX: Int, seedY: Int, seedFrame: Int = 0): TrackingResult {
    val client = OkHttpClient.Builder()
        .connectTimeout(60, TimeUnit.SECONDS)
        .readTimeout(120, TimeUnit.SECONDS)
        .build()

    val requestBody = MultipartBody.Builder()
        .setType(MultipartBody.FORM)
        .addFormDataPart(
            "video",
            videoFile.name,
            videoFile.asRequestBody("video/mp4".toMediaType())
        )
        .addFormDataPart("seed_x", seedX.toString())
        .addFormDataPart("seed_y", seedY.toString())
        .addFormDataPart("seed_frame", seedFrame.toString())
        .build()

    val request = Request.Builder()
        .url("https://barbell-path-tracker-production.up.railway.app/track")
        .post(requestBody)
        .build()

    val response = client.newCall(request).execute()
    val json = response.body?.string()
    return Gson().fromJson(json, TrackingResult::class.java)
}
```

### Flutter (Dart)

```dart
Future<Map<String, dynamic>> trackBarbell(
  File videoFile,
  int seedX,
  int seedY, {
  int seedFrame = 0,
}) async {
  var request = http.MultipartRequest(
    'POST',
    Uri.parse('https://barbell-path-tracker-production.up.railway.app/track'),
  );

  request.files.add(await http.MultipartFile.fromPath('video', videoFile.path));
  request.fields['seed_x'] = seedX.toString();
  request.fields['seed_y'] = seedY.toString();
  request.fields['seed_frame'] = seedFrame.toString();

  var response = await request.send();
  var responseBody = await response.stream.bytesToString();

  return jsonDecode(responseBody);
}
```

---

## ⚠️ Notas Importantes

| Item                    | Valor                    |
| ----------------------- | ------------------------ |
| **Tamanho máximo**      | 500 MB                   |
| **Formatos suportados** | mp4, mov, avi, mkv, webm |
| **Timeout recomendado** | 120+ segundos            |
| **Duração máxima**      | 300 segundos (5 min)     |

### Fluxo recomendado na app:

1. **Gravar/selecionar vídeo** do exercício
2. **Chamar `/detect`** para obter coordenadas automáticas
3. **Mostrar frame analisado** com ponto sugerido ao utilizador
4. **Utilizador confirma ou ajusta** o ponto na barra
5. **Enviar para `/track`** com loading indicator
6. **Mostrar vídeo processado** com a trajetória

### Fluxo alternativo (modo automático completo):

1. **Gravar/selecionar vídeo** do exercício
2. **Chamar `/detect`** → obter `suggested_seed`
3. **Chamar `/track`** com as coordenadas detetadas
4. **Mostrar vídeo processado**

---

## 🔗 Links Úteis

- **Documentação Swagger**: https://barbell-path-tracker-production.up.railway.app/docs
- **Health Check**: https://barbell-path-tracker-production.up.railway.app/health
- **OpenAPI Schema**: https://barbell-path-tracker-production.up.railway.app/openapi.json
