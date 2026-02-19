"""
Script para selecionar o ponto inicial (seed point) no vídeo.
Clica na barra/disco para obter as coordenadas.
Pressiona 'q' para sair, 'n' para próximo frame, 'p' para frame anterior.
"""

import cv2
import sys

# Caminho do vídeo
VIDEO_PATH = r"C:\Users\joao.duarte\Documents\barbell-path-tracker\video2024-08-12-19-24-38-158.mp4"

# Variáveis globais
clicked_points = []
current_frame = 0

def mouse_callback(event, x, y, flags, param):
    """Callback para capturar cliques do rato."""
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_points.append((x, y, current_frame))
        print(f"\n✅ Ponto selecionado!")
        print(f"   seed_x: {x}")
        print(f"   seed_y: {y}")
        print(f"   seed_frame: {current_frame}")
        print(f"\nPodes usar estes valores no Postman!")

def main():
    global current_frame
    
    cap = cv2.VideoCapture(VIDEO_PATH)
    
    if not cap.isOpened():
        print(f"❌ Erro: Não foi possível abrir o vídeo: {VIDEO_PATH}")
        sys.exit(1)
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print("=" * 50)
    print("🎯 SELETOR DE SEED POINT")
    print("=" * 50)
    print(f"Vídeo: {VIDEO_PATH}")
    print(f"Resolução: {width}x{height}")
    print(f"Frames: {total_frames}")
    print(f"FPS: {fps:.2f}")
    print("=" * 50)
    print("\nControlos:")
    print("  • Clica na BARRA/DISCO para obter coordenadas")
    print("  • 'n' ou '→' = próximo frame")
    print("  • 'p' ou '←' = frame anterior")
    print("  • '+' = avançar 10 frames")
    print("  • '-' = recuar 10 frames")
    print("  • 'q' ou ESC = sair")
    print("=" * 50)
    
    cv2.namedWindow("Seleciona o Seed Point")
    cv2.setMouseCallback("Seleciona o Seed Point", mouse_callback)
    
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
        ret, frame = cap.read()
        
        if not ret:
            print("Fim do vídeo")
            break
        
        # Desenhar informações no frame
        display_frame = frame.copy()
        cv2.putText(display_frame, f"Frame: {current_frame}/{total_frames-1}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display_frame, "Clica na barra para obter coordenadas", 
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(display_frame, "q=sair | n=proximo | p=anterior", 
                    (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Desenhar pontos clicados
        for px, py, pf in clicked_points:
            if pf == current_frame:
                cv2.circle(display_frame, (px, py), 10, (0, 0, 255), 2)
                cv2.circle(display_frame, (px, py), 3, (0, 0, 255), -1)
                cv2.putText(display_frame, f"({px}, {py})", 
                           (px + 15, py), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        cv2.imshow("Seleciona o Seed Point", display_frame)
        
        key = cv2.waitKey(0) & 0xFF
        
        if key == ord('q') or key == 27:  # q ou ESC
            break
        elif key == ord('n') or key == 83:  # n ou seta direita
            current_frame = min(current_frame + 1, total_frames - 1)
        elif key == ord('p') or key == 81:  # p ou seta esquerda
            current_frame = max(current_frame - 1, 0)
        elif key == ord('+') or key == ord('='):
            current_frame = min(current_frame + 10, total_frames - 1)
        elif key == ord('-'):
            current_frame = max(current_frame - 10, 0)
    
    cap.release()
    cv2.destroyAllWindows()
    
    if clicked_points:
        print("\n" + "=" * 50)
        print("📋 RESUMO DOS PONTOS SELECIONADOS:")
        print("=" * 50)
        for i, (x, y, f) in enumerate(clicked_points, 1):
            print(f"  Ponto {i}: seed_x={x}, seed_y={y}, seed_frame={f}")
        
        # Último ponto
        x, y, f = clicked_points[-1]
        print("\n" + "=" * 50)
        print("🎯 VALORES PARA O POSTMAN (último ponto):")
        print("=" * 50)
        print(f'  "seed_x": "{x}"')
        print(f'  "seed_y": "{y}"')
        print(f'  "seed_frame": "{f}"')

if __name__ == "__main__":
    main()
