# BlurCam — desfoque/troca de fundo da webcam com IA (AMD + Windows)

Recorte de fundo em tempo real no estilo NVIDIA Broadcast, rodando nos aceleradores de IA da **RX 9070 XT** via **DirectML**.
Saída para qualquer app (Discord, OBS, Zoom, Teams, Meet) pela **OBS Virtual Camera**.

## Como usar

Dê dois cliques em `iniciar.bat`. Se quiser, crie um atalho para ele usando `assets/icon.ico`.

1. Na primeira vez, o app mede a velocidade do PC e escolhe o formato e o modelo sozinho. A câmera liga ao abrir o app (desligue em Avançado → Vídeo → **Ligar a câmera ao abrir**).
2. No app de chamada/stream, selecione a câmera **"OBS Virtual Camera"**.
3. Escolha o efeito; os ajustes dele aparecem logo abaixo. As 3 últimas imagens de fundo ficam guardadas para trocar com um clique. O modo **Avançado** (botão no topo ou F7) mostra todos os ajustes.
4. Para economizar recursos, desmarque **Mostrar prévia** (Avançado → Diagnóstico): a imagem continua indo normalmente para a câmera virtual (Meet etc.). Minimizar o app também pausa a preview.

Requisito: OBS Studio instalado (só pelo driver da câmera virtual; o OBS não precisa estar aberto).

**Primeira vez num PC novo:** é só dar dois cliques em `iniciar.bat`. Ele detecta que falta configurar e faz tudo sozinho — cria a `.venv`, instala as dependências do `requirements.txt` e baixa os modelos RVM (`rvm_resnet50_fp16.onnx` e `rvm_mobilenetv3_fp16.onnx`) das [releases oficiais](https://github.com/PeterL1n/RobustVideoMatting/releases/tag/v1.0.0) para a pasta `models\`. Se algo falhar no meio (ex.: internet), clicar de novo continua de onde parou. Nas próximas vezes o `.bat` abre o app direto, sem janela.

Pré-requisitos que o `.bat` não instala: **Python 3.12** (https://www.python.org/downloads/) e **OBS Studio** (pelo driver da câmera virtual). Se o Python não estiver instalado, o `.bat` avisa e para.

Instalação manual (alternativa): `py -3.12 -m venv .venv`, depois `.venv\Scripts\pip install -r requirements.txt`, e baixe os modelos acima para `models\` (o `rvm_mobilenetv3_fp32.onnx` é opcional, como fallback). Os modelos não ficam neste repositório. O grafo fundido (`fused_*.onnx`) é gerado automaticamente na primeira execução.

## Arquitetura

```
Câmera (MJPG) ──► Media Foundation decodifica para NV12 ──► thread de captura (só o quadro mais novo)
                     │  uint8 NV12, sem conversão de cor na CPU
                     ▼
        ┌──── UMA sessão ONNX Runtime + DirectML (GPU) ────┐
        │ NV12→RGB (faixa cheia JPEG), espelhar            │
        │ Robust Video Matting (recorrente, fp16)          │
        │   + leitura espelhada (recorte reforçado)        │
        │ estabilizador temporal + firmeza da borda        │
        │ desfoque mascarado (lente/bokeh) / imagem / cor  │
        │ composição + light wrap + conversão para NV12    │
        └──────────────────────────────────────────────────┘
                     │  uint8 NV12 (1,5 byte/pixel)
                     ▼
          OBS Virtual Camera (~0,3 ms)  +  preview
```

Decisões principais:

| Decisão | Por quê |
|---|---|
| **Robust Video Matting** (MobileNetV3 / ResNet50) | É *matting* (alfa contínuo), não só segmentação: cabelo e fone ficam com borda natural. É **recorrente**: usa os quadros anteriores, então a máscara não "pisca" entre quadros, que é o maior defeito de soluções baratas. |
| **ONNX Runtime + DirectML** | Caminho mais maduro e estável para GPU AMD no Windows. O fp16 roda nas unidades WMMA (IA) do RDNA4. |
| **Grafo fundido** (`graph_builder.py`) | Pré-processamento, IA, desfoque, composição e NV12 viram um único grafo na GPU. A CPU só envia o quadro bruto e recebe o pronto. Nenhuma conta em float na CPU. |
| **Desfoque mascarado** | `blur(img·(1−α)) / blur(1−α)`: a pessoa é removida antes de desfocar, então a cor dela não "vaza" como halo em volta da silhueta. |
| **NV12 gerado na GPU** | Formato nativo da câmera virtual. Mandar BGR custava 7,7 ms (1080p) / 12,3 ms (1440p) de CPU; NV12 custa 0,1 / 0,3 ms. |
| **Captura "último quadro"** | Quadros atrasados são descartados em vez de enfileirados, então a latência não acumula. |
| **Captura por Media Foundation em NV12** | Em modo bruto, o Media Foundation entrega a saída do decodificador MJPEG (NV12) sem converter para BGR; a conversão de cor e o espelhamento rodam no grafo da GPU. Medido em 1440p30, somando o app e o serviço de câmera do Windows (Frame Server): **~27% de um núcleo contra ~65%** do DirectShow, que convertia para BGR na CPU. A aceleração D3D11 do MSMF foi mais lenta (copia GPU→CPU). A lista de câmeras também vem do Media Foundation, então a OBS Virtual Camera, que é a própria saída do app, não aparece como entrada. |
| **Desfoque tipo lente (bokeh)** | Núcleo em disco no lugar do gaussiano, aplicado num espaço com gama expandida: pontos de luz do fundo viram discos de borda definida, como numa lente clara, em vez de sumirem num borrão. Custo desprezível (roda em baixa resolução). |
| **Light wrap** | Logo dentro do contorno da pessoa, mistura um pouco do fundo desfocado. A borda ganha a cor do fundo novo e a pessoa deixa de parecer recortada e colada. Medido com fundo verde: a faixa da borda puxa para o verde, o miolo do corpo praticamente não muda. |
| **Sem travar exposição/cor** | A Fifine K420 aceita os comandos de exposição e balanço de branco (IAMCameraControl/IAMVideoProcAmp), mas ignora: de −14 a −3 o brilho não mudou. E a exposição automática dela é estável (variação média de 0,07/255 por quadro em 20 s). Ela não tem controle de foco; o anti-cintilação já está em 60 Hz. |
| **IO binding (estado residente na GPU)** | Os estados recorrentes do RVM, o estado do estabilizador e a imagem de fundo nunca voltam para a CPU. 1440p caiu de ~15 ms para ~10 ms. |
| **Estabilizador temporal de borda** | Média móvel do alfa que só atua em variações pequenas (ruído, cintilação da borda). Movimento real passa direto, então não deixa rastro. Reduz a cintilação em ~30%. |
| **Recorte reforçado (flip TTA)** | O RVM recebe o quadro e sua versão espelhada num lote de 2 (cada um com seu estado recorrente), e as duas máscaras são somadas e divididas por 2 depois de desespelhar. Erros que só aparecem numa das leituras se cancelam. Na mesma sequência ao vivo: buracos −21% a −57%, ilhas até −43%, cintilação da borda −14%. Custa ~3 ms com resolução interna 288 e ~8 ms com 512. Avaliei modelos mais novos (MatAnyone 2, SAM2Matting, BiRefNet): ou não rodam em tempo real, ou exigem PyTorch/CUDA, ou têm licença não comercial. |
| **Sessão recriada ao trocar a resolução interna** | O DirectML só gera os kernels rápidos para o primeiro formato de tensor que a sessão vê. Trocar de tamanho sem recriar deixava tudo ~2,5× mais lento (28 ms contra 11 ms). |

## Detecção automática

`autotune.py` roda o grafo de verdade na GPU, da melhor qualidade para a mais leve, e fica com a primeira opção que usa até 80% do tempo de cada quadro. Não usa lista de placas: uma GPU nova funciona sem atualizar nada, e memória compartilhada, limite de energia e driver já entram na medida.

- Roda na primeira vez, no botão **Detectar melhor configuração** e quando a GPU ou o processador mudam.
- Quem mexe em formato, modelo, resolução interna ou recorte reforçado passa a ter uma escolha manual, que não é sobrescrita. O `settings.json` de versões anteriores também é mantido.
- O formato **Personalizado** aceita largura, altura e fps. Se a câmera não tiver o formato pedido (muitas não têm 540p), o app captura no 16:9 mais próximo e reduz antes da IA; o que está valendo aparece em Diagnóstico.

Na Radeon 740M (integrada do Ryzen 5 8500G) leva ~11 s e escolhe 540p 30, MobileNetV3, resolução interna 216.

| Radeon 740M, resolução interna 288 | MobileNetV3 | MobileNetV3 + reforçado | ResNet50 + reforçado |
|---|---|---|---|
| 720p | 37–40 ms | 59 ms | 95 ms |
| 1080p | 56 ms | 85 ms | 119 ms |
| 1440p | 84 ms | 139 ms | 181 ms |

## Acompanhar meu rosto

`framing.py` procura o rosto ~7 vezes por segundo (YuNet, ~2 ms de CPU) e move um recorte da câmera atrás dele, **antes** da IA: o trabalho da GPU não muda. O movimento é suave, ignora mexidas pequenas e, sem rosto por 1,5 s, abre para a imagem inteira. Para ter de onde aproximar, o app captura num formato maior que o de saída quando a câmera tem um sem perder fps (ex.: captura 720p, saída 540p). O zoom vai até 2x.

O modelo `assets/face_detection_yunet_2023mar.onnx` é do [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), licença MIT.

## Testes

`.venv\Scripts\python -m unittest discover -s tests`. Não precisam de GPU, câmera, OBS nem dos modelos: o motor roda na CPU com um modelo minúsculo criado pelo próprio teste.

## Desempenho medido (RX 9070 XT, 5800X3D, Fifine K420)

| Formato | Modelo | IA+composição | Latência captura→câmera virtual |
|---|---|---|---|
| 1080p | MobileNetV3 | ~8–9 ms | ~9 ms |
| 1080p | ResNet50 | ~9 ms | ~9 ms |
| 1440p | MobileNetV3 | ~11–15 ms | ~12 ms |
| 1440p | **ResNet50 (padrão)** | **~11–13 ms** | **~12 ms** |

Uso de CPU em 1440p30 com recorte reforçado, somando o app e o serviço de câmera do Windows: **~0,8 núcleo com a preview desligada** e **~1 núcleo com a preview ligada** (~6% do 5800X3D). A maior parte (~45–50% de um núcleo) é o DirectML montando os comandos das centenas de operações do grafo a cada quadro; a decodificação da câmera custa ~27%. A preview reduz os planos NV12 antes de converter a cor (converter o quadro 1440p inteiro custava quase um núcleo).

Capacidade da GPU: ~115 fps em 1080p e ~55–65 fps em 1440p, ou seja, sobra folga para 60 fps reais.

## Por que este é o padrão (medido)

`quality_eval.py` compara configurações na mesma sequência ao vivo, com os quadros só na memória:

| Configuração | Buracos (px) | Ilhas (px) | Cintilação |
|---|---|---|---|
| MobileNetV3 288 | 9.635 | 1.417 | 0,028 |
| **ResNet50 288** | **4.339** | **39** | 0,023 |
| ResNet50 384 | 8.274 | 57 | 0,021 |
| ResNet50 512 | 5.897 | 31 | 0,025 |
| ResNet50 + estabilizador | — | — | **~0,015** |

Para enquadramento de busto (webcam de mesa), **ResNet50 + 288 + estabilizador** é o melhor resultado. Subir a resolução interna não melhora, como os autores do RVM recomendam. 384/512 só ajudam quando o corpo inteiro aparece pequeno no quadro.

## Ajustes

- **Firmeza da borda**: corta o alfa semitransparente. Aumente se aparecer "fantasma" do fundo perto do corpo.
- **Remover reflexo de cor na borda**: usa a cor de primeiro plano estimada pelo RVM. Ajuda com fundo de cor forte.
- **Resolução interna da IA**: resolução em que o RVM vê a imagem (o refinador devolve o alfa em resolução cheia). Recomendada: 288.
- **Estabilização da borda**: anti-cintilação (padrão 50). Suba se a borda "tremer"; baixe se notar atraso na borda em movimentos lentos.
- **Desfoque tipo lente** (padrão ligado): as luzes do fundo viram bolinhas de bokeh. Desligado, o desfoque volta a ser gaussiano.
- **Luz do fundo na borda** (padrão 30): light wrap. Mistura o fundo na borda do recorte. Suba se parecer recortado e colado; baixe se a borda ficar com a cor do fundo demais.
- **Recorte reforçado** (padrão ligado): o RVM também lê a imagem espelhada e as duas máscaras são combinadas. Menos buracos (fone, cabelo) e menos tremor na borda.
- **Ver máscara**: mostra o recorte em preto e branco, para diagnosticar falhas.
- **Mostrar prévia**: desmarque para economizar recursos. A câmera virtual continua recebendo a imagem.
- **Reiniciar o recorte**: zera a memória recorrente, por exemplo depois de uma mudança brusca de cena.

## Roadmap

1. **Câmera virtual nativa do Windows 11** (`MFCreateVirtualCamera`, DLL C++). Remove a dependência do OBS e aparece também em apps só-Media Foundation (Câmera do Windows, novo Teams).
2. **Testar MIGraphX EP / Windows ML** (stack AMD/ROCm no Windows) contra o DirectML.
3. **Captura de grafo do DirectML** (entradas e saídas residentes na GPU, formas fixas), para tirar parte dos ~45% de núcleo que o DirectML gasta montando os comandos a cada quadro.
4. Empacotar como `.exe` (PyInstaller/Nuitka) com ícone na bandeja e atalho de teclado.

## Licença dos modelos

Os pesos do Robust Video Matting são **GPL-3.0**. Para uso pessoal não há problema. Para distribuir o app de forma fechada/comercial, é preciso trocar o modelo ou abrir o código sob GPL.
