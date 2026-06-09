import cv2
import numpy as np
import sys

def rastrear_com_kalman(caminho_video):
    """
    Rastreia um objeto colorido em um vídeo usando Filtro de Kalman
    """
    
    # Abrir o vídeo
    cap = cv2.VideoCapture(caminho_video)
    
    if not cap.isOpened():
        print(f"Erro: Não foi possível abrir o vídeo {caminho_video}")
        return
    
    # Obter informações do vídeo
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Criar janela com trackbars para ajustar as cores
    cv2.namedWindow('Ajuste de Cores')
    cv2.createTrackbar('H Min', 'Ajuste de Cores', 0, 179, lambda x: None)
    cv2.createTrackbar('H Max', 'Ajuste de Cores', 179, 179, lambda x: None)
    cv2.createTrackbar('S Min', 'Ajuste de Cores', 50, 255, lambda x: None)
    cv2.createTrackbar('S Max', 'Ajuste de Cores', 255, 255, lambda x: None)
    cv2.createTrackbar('V Min', 'Ajuste de Cores', 50, 255, lambda x: None)
    cv2.createTrackbar('V Max', 'Ajuste de Cores', 255, 255, lambda x: None)
    
    # Inicializar Kalman Filter
    kalman = cv2.KalmanFilter(4, 2)  # 4 estados (x,y,vx,vy), 2 medições (x,y)
    
    # Matriz de transição (modelo de movimento)
    kalman.transitionMatrix = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ], np.float32)
    
    # Matriz de medição (só medimos posição x,y)
    kalman.measurementMatrix = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ], np.float32)
    
    # Matriz de covariância do processo (incerteza do modelo)
    kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
    
    # Matriz de covariância da medição (incerteza do sensor/detector)
    kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1
    
    # Matriz de covariância do erro inicial
    kalman.errorCovPost = np.eye(4, dtype=np.float32) * 100
    
    # Variáveis para controle
    kalman_inicializado = False
    pausado = False
    ultimo_ponto = None
    
    print("\n=== INSTRUÇÕES ===")
    print("1. Ajuste os trackbars para isolar a cor do objeto")
    print("2. Pressione 'ESPAÇO' para pausar/continuar")
    print("3. Pressione 'R' para resetar o Kalman")
    print("4. Pressione 'ESC' para sair")
    print("\nDica: Use um objeto de cor VIVIDA (bola vermelha, verde, azul)")
    print("================================\n")
    
    while True:
        if not pausado:
            ret, frame = cap.read()
            if not ret:
                # Reiniciar o vídeo quando terminar
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
        
        if not ret:
            continue
            
        # Converter para HSV (melhor para segmentação por cor)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Pegar valores dos trackbars
        h_min = cv2.getTrackbarPos('H Min', 'Ajuste de Cores')
        h_max = cv2.getTrackbarPos('H Max', 'Ajuste de Cores')
        s_min = cv2.getTrackbarPos('S Min', 'Ajuste de Cores')
        s_max = cv2.getTrackbarPos('S Max', 'Ajuste de Cores')
        v_min = cv2.getTrackbarPos('V Min', 'Ajuste de Cores')
        v_max = cv2.getTrackbarPos('V Max', 'Ajuste de Cores')
        
        # Criar máscara da cor
        lower = np.array([h_min, s_min, v_min])
        upper = np.array([h_max, s_max, v_max])
        mask = cv2.inRange(hsv, lower, upper)
        
        # Limpar ruído
        mask = cv2.erode(mask, None, iterations=1)
        mask = cv2.dilate(mask, None, iterations=2)
        
        # Encontrar contornos
        contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Variáveis para armazenar medição
        medicao_x = None
        medicao_y = None
        objeto_encontrado = False
        
        # Se encontrou contornos, pegar o maior
        if contornos:
            maior_contorno = max(contornos, key=cv2.contourArea)
            area = cv2.contourArea(maior_contorno)
            
            # Só considerar se área for significativa
            if area > 500:  # Ajuste este valor conforme necessário
                # Calcular centro do contorno
                M = cv2.moments(maior_contorno)
                if M["m00"] != 0:
                    medicao_x = int(M["m10"] / M["m00"])
                    medicao_y = int(M["m01"] / M["m00"])
                    objeto_encontrado = True
                    
                    # Desenhar círculo da MEDIÇÃO (VERMELHO - sem filtro)
                    cv2.circle(frame, (medicao_x, medicao_y), 10, (0, 0, 255), -1)
                    cv2.circle(frame, (medicao_x, medicao_y), 15, (0, 0, 255), 2)
                    
                    # Desenhar contorno do objeto
                    cv2.drawContours(frame, [maior_contorno], -1, (0, 255, 0), 2)
        
        # Aplicar KALMAN
        if objeto_encontrado:
            # Se encontrou o objeto, inicializar Kalman se necessário
            if not kalman_inicializado:
                # CORREÇÃO: converter para o formato que o OpenCV espera
                state = np.array([[float(medicao_x)], [float(medicao_y)], [0.0], [0.0]], dtype=np.float32)
                kalman.statePost = state
                kalman_inicializado = True
                ultimo_ponto = (medicao_x, medicao_y)
            else:
                # Fazer PREDIÇÃO
                predicao = kalman.predict()
                
                # Preparar medição
                medicao = np.array([[float(medicao_x)], [float(medicao_y)]], dtype=np.float32)
                
                # CORRIGIR com a medição
                estimado = kalman.correct(medicao)
                
                # CORREÇÃO: extrair valores corretamente
                kalman_x = int(round(float(estimado[0])))
                kalman_y = int(round(float(estimado[1])))
                
                # Desenhar ESTIMATIVA do Kalman (AZUL)
                cv2.circle(frame, (kalman_x, kalman_y), 12, (255, 0, 0), -1)
                cv2.circle(frame, (kalman_x, kalman_y), 18, (255, 0, 0), 2)
                
                # Desenhar linha da trajetória estimada
                if ultimo_ponto is not None:
                    cv2.line(frame, ultimo_ponto, (kalman_x, kalman_y), (255, 0, 0), 2)
                ultimo_ponto = (kalman_x, kalman_y)
        else:
            # Se não encontrou objeto, apenas predizer (modo cego)
            if kalman_inicializado:
                predicao = kalman.predict()
                
                # CORREÇÃO: extrair valores corretamente
                kalman_x = int(round(float(predicao[0])))
                kalman_y = int(round(float(predicao[1])))
                
                # Desenhar estimativa (AZUL CLARO - modo predição)
                cv2.circle(frame, (kalman_x, kalman_y), 12, (255, 150, 0), -1)
                cv2.circle(frame, (kalman_x, kalman_y), 18, (255, 150, 0), 2)
                
                # Desenhar texto indicando que está em modo predição
                cv2.putText(frame, "MODO PREDICAO (objeto perdido)", 
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.7, (0, 0, 255), 2)
                
                # Desenhar linha da trajetória
                if ultimo_ponto is not None:
                    cv2.line(frame, ultimo_ponto, (kalman_x, kalman_y), (255, 150, 0), 2)
                ultimo_ponto = (kalman_x, kalman_y)
        
        # Adicionar informações na tela (evitando problemas de fonte)
        cv2.putText(frame, "VERMELHO: Medicao (sem filtro)", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (0, 0, 255), 2)
        cv2.putText(frame, "AZUL: Kalman (filtrado)", 
                   (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (255, 0, 0), 2)
        
        # Mostrar status do Kalman
        if kalman_inicializado:
            cv2.putText(frame, "Kalman: ATIVO", 
                       (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "Kalman: AGUARDANDO OBJETO", 
                       (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (0, 0, 255), 2)
        
        # Adicionar controles na tela
        cv2.putText(frame, "ESPACO: Pausar | R: Reset | ESC: Sair", 
                   (10, altura - 20), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.5, (255, 255, 255), 1)
        
        # Mostrar a máscara (pequena, no canto) - evitar erro de shape
        if mask.shape[0] > 0 and mask.shape[1] > 0:
            mask_pequena = cv2.resize(mask, (200, 150))
            if frame[0:150, 0:200].shape[:2] == mask_pequena.shape:
                frame[0:150, 0:200] = cv2.cvtColor(mask_pequena, cv2.COLOR_GRAY2BGR)
        
        # Mostrar resultado
        cv2.imshow('Rastreamento com Filtro de Kalman', frame)
        
        # Controles de teclado
        tecla = cv2.waitKey(30) & 0xFF
        
        if tecla == 27:  # ESC
            break
        elif tecla == 32:  # ESPAÇO
            pausado = not pausado
        elif tecla == ord('r') or tecla == ord('R'):  # Reset Kalman
            kalman_inicializado = False
            kalman.statePost = np.zeros((4, 1), np.float32)
            kalman.errorCovPost = np.eye(4, dtype=np.float32) * 100
            ultimo_ponto = None
            print("Kalman resetado!")
    
    # Limpar
    cap.release()
    cv2.destroyAllWindows()

# Executar
if __name__ == "__main__":
    # Verificar se passou o caminho do vídeo
    if len(sys.argv) > 1:
        caminho = sys.argv[1]
    else:
        # Se não passou, usar um exemplo ou pedir
        print("Como usar:")
        print("  python kalman_tracker.py caminho/do/video.mp4")
        print("\nOu digite o caminho do vídeo agora:")
        caminho = input("Caminho do vídeo: ").strip()
    
    rastrear_com_kalman(caminho)