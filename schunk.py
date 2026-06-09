import cv2
import numpy as np
import sys
import os

def detectar_bola(imagem, nome_janela="Ajuste"):
    """
    Detecta a posição da bola branca em fundo preto
    Retorna (x, y) do centro da bola
    """
    # Converter para cinza
    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    
    # Aplicar limiar (bola branca fica em destaque)
    _, thresh = cv2.threshold(cinza, 200, 255, cv2.THRESH_BINARY)
    
    # Limpar ruídos pequenos
    kernel = np.ones((3,3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    # Encontrar contornos
    contornos, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contornos:
        print(f"⚠️  Nenhuma bola detectada em {nome_janela}")
        print("   Verifique se a bola é BRANCA e o fundo é PRETO")
        return None, None
    
    # Pegar o maior contorno (assumindo que é a bola)
    maior_contorno = max(contornos, key=cv2.contourArea)
    area = cv2.contourArea(maior_contorno)
    
    if area < 100:
        print(f"⚠️  Área detectada muito pequena ({area}) em {nome_janela}")
        return None, None
    
    # Calcular centro
    M = cv2.moments(maior_contorno)
    if M["m00"] == 0:
        return None, None
    
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    
    return cx, cy

def horn_schunck_simples(img1, img2):
    """
    Implementa Horn-Schunck para rastrear movimento da bola
    """
    # Converter para float para cálculos
    img1_float = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).astype(np.float32)
    img2_float = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).astype(np.float32)
    
    # Calcular derivadas espaciais e temporal
    # Ix = derivada em x, Iy = derivada em y, It = derivada no tempo
    kernel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    kernel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    
    Ix = cv2.filter2D(img1_float, -1, kernel_x)
    Iy = cv2.filter2D(img1_float, -1, kernel_y)
    It = img2_float - img1_float
    
    # Inicializar campo de fluxo
    u = np.zeros_like(img1_float)  # movimento horizontal
    v = np.zeros_like(img1_float)  # movimento vertical
    
    # Parâmetros do Horn-Schunck
    alpha = 0.5  # fator de suavidade
    iteracoes = 100
    
    # Aplicar o algoritmo iterativamente
    for _ in range(iteracoes):
        # Calcular médias dos vizinhos
        kernel_media = np.array([[0, 0.25, 0], 
                                  [0.25, 0, 0.25], 
                                  [0, 0.25, 0]], dtype=np.float32)
        
        u_avg = cv2.filter2D(u, -1, kernel_media)
        v_avg = cv2.filter2D(v, -1, kernel_media)
        
        # Calcular denominador
        denominador = alpha**2 + Ix**2 + Iy**2
        
        # Atualizar u e v
        u = u_avg - (Ix * (Ix * u_avg + Iy * v_avg + It)) / denominador
        v = v_avg - (Iy * (Ix * u_avg + Iy * v_avg + It)) / denominador
    
    return u, v

def criar_visualizacao(img1, img2, x1, y1, x2, y2, u, v):
    """
    Cria uma imagem com a trajetória e vetores de movimento
    """
    # Criar imagem de saída (usar a primeira imagem como base)
    resultado = img1.copy()
    
    # 1. Desenhar POSIÇÃO INICIAL (Círculo VERDE)
    cv2.circle(resultado, (x1, y1), 15, (0, 255, 0), 3)
    cv2.circle(resultado, (x1, y1), 5, (0, 255, 0), -1)
    cv2.putText(resultado, "Posicao Inicial", (x1 - 50, y1 - 15), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # 2. Desenhar POSIÇÃO FINAL (Círculo VERMELHO)
    cv2.circle(resultado, (x2, y2), 15, (0, 0, 255), 3)
    cv2.circle(resultado, (x2, y2), 5, (0, 0, 255), -1)
    cv2.putText(resultado, "Posicao Final", (x2 - 40, y2 - 15), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    # 3. Desenhar TRAJETÓRIA (linha AZUL pontilhada)
    cv2.line(resultado, (x1, y1), (x2, y2), (255, 0, 0), 3)
    
    # Adicionar pontilhado (opcional)
    distancia = int(np.sqrt((x2-x1)**2 + (y2-y1)**2))
    for i in range(0, distancia, 10):
        t = i / distancia
        px = int(x1 + t * (x2 - x1))
        py = int(y1 + t * (y2 - y1))
        cv2.circle(resultado, (px, py), 2, (255, 0, 0), -1)
    
    # 4. Desenhar VETOR de movimento (seta AZUL grossa)
    cv2.arrowedLine(resultado, (x1, y1), (x2, y2), (255, 100, 0), 3, tipLength=0.2)
    
    # 5. Desenhar o CAMPO DE FLUXO (Horn-Schunck) - a cada 30 pixels
    altura, largura = u.shape
    for y in range(0, altura, 30):
        for x in range(0, largura, 30):
            # Pegar movimento médio na região
            dx = int(np.mean(u[max(0,y-10):min(altura,y+10), max(0,x-10):min(largura,x+10)]))
            dy = int(np.mean(v[max(0,y-10):min(altura,y+10), max(0,x-10):min(largura,x+10)]))
            
            # Só desenhar se houver movimento significativo
            if abs(dx) > 2 or abs(dy) > 2:
                # Quanto maior o movimento, mais intensa a cor
                intensidade = min(255, int(np.sqrt(dx**2 + dy**2) * 3))
                cor = (0, intensidade, 255 - intensidade)  # Varia entre azul e verde
                cv2.arrowedLine(resultado, (x, y), (x + dx, y + dy), cor, 1, tipLength=0.3)
    
    # 6. Adicionar informações
    # Texto com a distância
    distancia_pixels = np.sqrt((x2-x1)**2 + (y2-y1)**2)
    cv2.putText(resultado, f"Distancia: {distancia_pixels:.1f} pixels", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Texto com o ângulo
    angulo = np.arctan2(y2-y1, x2-x1) * 180 / np.pi
    cv2.putText(resultado, f"Angulo: {angulo:.1f} graus", 
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Legenda
    cv2.putText(resultado, "VERDE: Inicio | VERMELHO: Fim | AZUL: Trajetoria", 
                (10, resultado.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                0.5, (255, 255, 255), 1)
    
    return resultado

def main():
    print("\n" + "="*60)
    print("   HORN-SCHUNCK - Deteccao de Movimento da Bola")
    print("="*60 + "\n")
    
    # Verificar argumentos
    if len(sys.argv) != 3:
        print("Como usar:")
        print("  python horn_schunck_bola.py imagem1.jpg imagem2.jpg")
        print("\nExemplo:")
        print("  python horn_schunck_bola.py bola_esquerda.jpg bola_direita.jpg")
        print("\nRequisitos:")
        print("  - Fundo PRETO")
        print("  - Bola BRANCA")
        print("  - Mesmo tamanho de imagem")
        return
    
    caminho_img1 = sys.argv[1]
    caminho_img2 = sys.argv[2]
    
    # Verificar se arquivos existem
    if not os.path.exists(caminho_img1):
        print(f"Erro: {caminho_img1} nao encontrado!")
        return
    if not os.path.exists(caminho_img2):
        print(f"Erro: {caminho_img2} nao encontrado!")
        return
    
    print("📷 Carregando imagens...")
    img1 = cv2.imread(caminho_img1)
    img2 = cv2.imread(caminho_img2)
    
    if img1 is None or img2 is None:
        print("Erro ao carregar as imagens!")
        return
    
    # Redimensionar se necessário (opcional, para garantir mesmo tamanho)
    if img1.shape != img2.shape:
        print("⚠️  Imagens com tamanhos diferentes! Redimensionando...")
        altura = min(img1.shape[0], img2.shape[0])
        largura = min(img1.shape[1], img2.shape[1])
        img1 = cv2.resize(img1, (largura, altura))
        img2 = cv2.resize(img2, (largura, altura))
    
    print("🔍 Detectando bola na imagem 1...")
    x1, y1 = detectar_bola(img1, "Imagem 1")
    
    print("🔍 Detectando bola na imagem 2...")
    x2, y2 = detectar_bola(img2, "Imagem 2")
    
    if x1 is None or x2 is None:
        print("\n❌ ERRO: Nao foi possivel detectar a bola em uma das imagens!")
        print("\nSolucoes:")
        print("  1. Certifique-se que a bola e BRANCA")
        print("  2. Certifique-se que o fundo e PRETO")
        print("  3. Aumente o contraste da imagem")
        return
    
    print(f"\n✅ Bola detectada!")
    print(f"   Imagem 1: posicao ({x1}, {y1})")
    print(f"   Imagem 2: posicao ({x2}, {y2})")
    
    distancia = np.sqrt((x2-x1)**2 + (y2-y1)**2)
    print(f"   Distancia percorrida: {distancia:.1f} pixels")
    
    print("\n🔄 Aplicando Horn-Schunck...")
    u, v = horn_schunck_simples(img1, img2)
    
    print("🎨 Criando visualizacao...")
    resultado = criar_visualizacao(img1, img2, x1, y1, x2, y2, u, v)
    
    # Salvar resultado
    nome_saida = "resultado_movimento.jpg"
    cv2.imwrite(nome_saida, resultado)
    print(f"\n💾 Imagem salva como: {nome_saida}")
    
    # Mostrar imagens
    print("\n🖼️  Mostrando resultados...")
    print("   Pressione qualquer tecla para fechar cada janela")
    
    # Mostrar imagem 1 com detecção
    img1_com_bola = img1.copy()
    cv2.circle(img1_com_bola, (x1, y1), 15, (0, 255, 0), 3)
    cv2.circle(img1_com_bola, (x1, y1), 5, (0, 255, 0), -1)
    cv2.imshow("Imagem 1 - Bola detectada", img1_com_bola)
    cv2.waitKey(0)
    
    # Mostrar imagem 2 com detecção
    img2_com_bola = img2.copy()
    cv2.circle(img2_com_bola, (x2, y2), 15, (0, 0, 255), 3)
    cv2.circle(img2_com_bola, (x2, y2), 5, (0, 0, 255), -1)
    cv2.imshow("Imagem 2 - Bola detectada", img2_com_bola)
    cv2.waitKey(0)
    
    # Mostrar resultado final
    cv2.imshow("RESULTADO FINAL - Trajetoria e Campo de Fluxo", resultado)
    cv2.waitKey(0)
    
    cv2.destroyAllWindows()
    
    print("\n" + "="*60)
    print("   FINALIZADO!")
    print("="*60)
    print("\nO que voce esta vendo na imagem final:")
    print("  🟢 Circulo VERDE: Posicao inicial da bola")
    print("  🔴 Circulo VERMELHO: Posicao final da bola")
    print("  🔵 Linha AZUL: Trajetoria reta da bola")
    print("  📍 Pontos azuis: Amostras da trajetoria")
    print("  🏹 Setas coloridas: Movimento detectado pelo Horn-Schunck")
    print("     (Quanto maior a seta, maior o movimento)")
    print("\nSalve a imagem 'resultado_movimento.jpg' para usar no seminario!")

if __name__ == "__main__":
    main()