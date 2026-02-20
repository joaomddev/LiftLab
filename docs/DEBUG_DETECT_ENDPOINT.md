# 🔍 Debug Detect Endpoint - Documentação

> **Endpoint:** `POST /debug/detect`  
> **Tag:** Debug  
> **Swagger UI:** [/docs](https://barbell-path-tracker-production.up.railway.app/docs)

---

## Descrição

Endpoint de debug para verificar se a **deteção do disco da barra** está a funcionar corretamente.

Recebe uma **imagem** (frame capturado do vídeo) + coordenadas em percentagem do ponto onde o utilizador marcou o peso, e devolve informação sobre o círculo detectado nessa posição.

### Quando usar?

- Para verificar se as coordenadas que a app envia correspondem ao sítio correto no frame
- Para diagnosticar problemas de tracking (o tracking depende da deteção inicial)
- Para testar diferentes posições de seed antes de enviar o vídeo completo para `/analyze/full`

### Vantagem vs enviar vídeo

| Método | Tempo típico |
|--------|-------------|
| Enviar vídeo (antigo) | 5-15s |
| **Enviar imagem (atual)** | **< 1s** |

---

## Request

**Method:** `POST`  
**Content-Type:** `multipart/form-data`

### Parâmetros

| Campo | Tipo | Obrigatório | Descrição |
|-------|------|-------------|-----------|
| `image` | File | ✅ | Imagem/frame do vídeo (jpg, jpeg, png, bmp, webp). Máximo 20 MB |
| `seed_x` | float | ✅ | Posição X do peso em **% da largura** (0 = esquerda, 100 = direita) |
| `seed_y` | float | ✅ | Posição Y do peso em **% da altura** (0 = topo, 100 = fundo) |

### Coordenadas em percentagem

As coordenadas são enviadas como **percentagem** (0–100) das dimensões da imagem:

```
seed_x = (pixel_x / image_width) * 100
seed_y = (pixel_y / image_height) * 100
```

**Exemplo:** Numa imagem 1080×1920, se o peso está na posição (360, 1042):
- `seed_x = (360 / 1080) * 100 = 33.33`
- `seed_y = (1042 / 1920) * 100 = 54.27`

---

## Response

**Content-Type:** `application/json`

### Disco detectado ✅

```json
{
  "detected": true,
  "seed_px": {
    "x": 360,
    "y": 1042
  },
  "seed_pct": {
    "x": 33.33,
    "y": 54.27
  },
  "frame_size": {
    "width": 1080,
    "height": 1920
  },
  "circle": {
    "center_x": 355,
    "center_y": 1038,
    "radius": 77,
    "center_x_pct": 32.87,
    "center_y_pct": 54.06,
    "radius_pct": 4.01,
    "confidence": 0.95,
    "area_px": 18626.5,
    "bbox": {
      "x": 278,
      "y": 961,
      "width": 154,
      "height": 154
    }
  }
}
```

### Disco não detectado ❌

```json
{
  "detected": false,
  "seed_px": {
    "x": 360,
    "y": 1042
  },
  "seed_pct": {
    "x": 33.33,
    "y": 54.27
  },
  "frame_size": {
    "width": 1080,
    "height": 1920
  },
  "circle": null,
  "message": "Nenhum disco circular detectado nesta posição."
}
```

### Campos da resposta

| Campo | Tipo | Descrição |
|-------|------|-----------|
| `detected` | bool | Se foi encontrado um disco circular na posição |
| `seed_px.x` | int | Coordenada X convertida para pixels |
| `seed_px.y` | int | Coordenada Y convertida para pixels |
| `seed_pct.x` | float | Coordenada X original em % (como enviada) |
| `seed_pct.y` | float | Coordenada Y original em % (como enviada) |
| `frame_size.width` | int | Largura da imagem em pixels |
| `frame_size.height` | int | Altura da imagem em pixels |
| `circle.center_x` | int | Centro X do disco detectado (pixels) |
| `circle.center_y` | int | Centro Y do disco detectado (pixels) |
| `circle.radius` | int | Raio do disco em pixels |
| `circle.center_x_pct` | float | Centro X do disco em **%** da largura (para desenhar no frontend) |
| `circle.center_y_pct` | float | Centro Y do disco em **%** da altura (para desenhar no frontend) |
| `circle.radius_pct` | float | Raio em **%** da maior dimensão (para desenhar no frontend) |
| `circle.confidence` | float | Confiança da deteção (0-1) |
| `circle.area_px` | float | Área do disco em pixels² (π × r²) |
| `circle.bbox` | object | Bounding box do disco (x, y, width, height) |

### 🎨 Como desenhar no frontend

Com os campos `_pct`, desenhar o círculo é direto — sem precisar de saber a resolução original:

```typescript
// Exemplo: canvas ou overlay sobre o vídeo
const videoWidth = videoElement.clientWidth;
const videoHeight = videoElement.clientHeight;

const cx = (circle.center_x_pct / 100) * videoWidth;
const cy = (circle.center_y_pct / 100) * videoHeight;
const r  = (circle.radius_pct / 100) * Math.max(videoWidth, videoHeight);

ctx.beginPath();
ctx.arc(cx, cy, r, 0, 2 * Math.PI);
ctx.strokeStyle = '#00FF00';
ctx.lineWidth = 3;
ctx.stroke();
```

---

## Exemplos

### cURL

```bash
curl -X POST "https://barbell-path-tracker-production.up.railway.app/debug/detect" \
  -F "image=@frame.jpg" \
  -F "seed_x=33.33" \
  -F "seed_y=54.27"
```

### Postman

1. **Method:** `POST`
2. **URL:** `{{railway_url}}/debug/detect`
3. **Body → form-data:**

| Key | Type | Value |
|-----|------|-------|
| `image` | **File** | *(selecionar .jpg ou .png)* |
| `seed_x` | Text | `33.33` |
| `seed_y` | Text | `54.27` |

### Swift (iOS)

```swift
func debugDetect(frame: UIImage, seedX: Double, seedY: Double) async throws -> [String: Any] {
    let url = URL(string: "\(baseURL)/debug/detect")!
    var request = URLRequest(url: url)
    request.httpMethod = "POST"
    
    let boundary = UUID().uuidString
    request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
    
    var body = Data()
    
    // Image
    let imageData = frame.jpegData(compressionQuality: 0.8)!
    body.append("--\(boundary)\r\n".data(using: .utf8)!)
    body.append("Content-Disposition: form-data; name=\"image\"; filename=\"frame.jpg\"\r\n".data(using: .utf8)!)
    body.append("Content-Type: image/jpeg\r\n\r\n".data(using: .utf8)!)
    body.append(imageData)
    body.append("\r\n".data(using: .utf8)!)
    
    // seed_x
    body.append("--\(boundary)\r\n".data(using: .utf8)!)
    body.append("Content-Disposition: form-data; name=\"seed_x\"\r\n\r\n".data(using: .utf8)!)
    body.append("\(seedX)\r\n".data(using: .utf8)!)
    
    // seed_y
    body.append("--\(boundary)\r\n".data(using: .utf8)!)
    body.append("Content-Disposition: form-data; name=\"seed_y\"\r\n\r\n".data(using: .utf8)!)
    body.append("\(seedY)\r\n".data(using: .utf8)!)
    
    body.append("--\(boundary)--\r\n".data(using: .utf8)!)
    request.httpBody = body
    
    let (data, _) = try await URLSession.shared.data(for: request)
    return try JSONSerialization.jsonObject(with: data) as! [String: Any]
}
```

### Kotlin (Android)

```kotlin
suspend fun debugDetect(bitmap: Bitmap, seedX: Double, seedY: Double): JSONObject {
    val stream = ByteArrayOutputStream()
    bitmap.compress(Bitmap.CompressFormat.JPEG, 80, stream)
    val imageBytes = stream.toByteArray()

    val body = MultipartBody.Builder()
        .setType(MultipartBody.FORM)
        .addFormDataPart("image", "frame.jpg",
            imageBytes.toRequestBody("image/jpeg".toMediaType()))
        .addFormDataPart("seed_x", seedX.toString())
        .addFormDataPart("seed_y", seedY.toString())
        .build()

    val request = Request.Builder()
        .url("$baseUrl/debug/detect")
        .post(body)
        .build()

    val response = client.newCall(request).execute()
    return JSONObject(response.body!!.string())
}
```

---

## Códigos de Erro

| Código | Situação |
|--------|----------|
| `400` | Formato de imagem não suportado |
| `400` | Imagem demasiado grande (> 20 MB) |
| `400` | Imagem corrompida / não legível |
| `500` | Erro interno no processamento |

---

## Notas

- Este endpoint é **apenas para debug** — não é necessário chamar antes de `/analyze/full`
- O `/analyze/full` já faz a deteção internamente com `auto_detect=true`
- Se o disco **não é detectado**, o `/analyze/full` usa as coordenadas do clique diretamente como seed point para o tracker CSRT (funciona bem mesmo sem deteção circular)
- A imagem pode ser um screenshot/frame capturado na app — não precisa de ser de alta qualidade
