import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

caminho_arquivo = "videos/videoteste.mp4"

print("Iniciando detecção na CPU... (Pressione 'q' na janela do vídeo para sair)")

results = model.predict(
    source=caminho_arquivo,
    classes=[0],      # 0 é o ID da classe 'person' (pessoa) no COCO dataset
    conf=0.15,        # Confiança mínima (0.15 é bom para manequins difíceis na água)
    imgsz=640,        # Tamanho da imagem (640 é padrão, 320 fica mais rápido mas menos preciso)
    stream=True       # Gerador (melhor gerenciamento de memória)
)

for r in results:
    frame_com_box = r.plot()
    cv2.imshow("Teste Manequim (CPU)", frame_com_box)
    
    # Se apertar 'q', para o loop
    if cv2.waitKey(1) == ord('q'):
        break

cv2.destroyAllWindows()
print("Teste finalizado.")