"""Textos de ajuda da interface: o que é cada parâmetro e como ele influencia o treino.

Aparecem no "?" ao lado de cada campo. Chave = "seção.parâmetro".
OPTION_HELP explica cada opção das listas de seleção.
Ao criar um parâmetro novo no schema, acrescente o texto aqui (há um teste que cobra isso).
"""

SECTION_HELP = {
    "experiment": "Identifica a rodada. Não muda o treino, exceto a semente.",
    "data": "Quais imagens o modelo vê e em que tamanho.",
    "model": "Qual rede treinar e de onde ela começa (pesos pré-treinados, outra rodada ou do zero).",
    "train": "Como o treino é conduzido: estratégia, duração, lote e hardware.",
    "optimizer": "O otimizador decide como o erro de cada lote vira ajuste nos pesos.",
    "scheduler": "Como o learning rate (tamanho do passo) muda ao longo do treino.",
    "options": "Opções que só existem na família escolhida (no RF-DETR: os pesos de cada parte da perda, "
               "que mede o erro). Mudam conforme o modelo.",
    "augment": "Variações aleatórias aplicadas às imagens de treino para o modelo generalizar melhor. "
               "Nunca são aplicadas na validação. O padrão é o preset aéreo do RF-DETR.",
    "eval": "Como as previsões são filtradas antes de calcular o Mask AP. Iguais para todos os modelos.",
    "export": "Exportação para ONNX, o formato exigido na entrega da competição.",
}

HELP = {
    # ------------------------------------------------------------ experimento
    "experiment.name": "**Nome da rodada.** Vira parte do nome da pasta em `runs/`. Não afeta o treino.",
    "experiment.seed": "**Semente aleatória.** Controla os sorteios do treino (ordem das imagens, augmentation, "
                       "pesos iniciais). Mesma semente + mesma configuração ≈ mesmo resultado. Para saber se uma "
                       "melhora é real, repita com 2 ou 3 sementes: se a diferença for menor que a variação entre "
                       "sementes, é ruído.",
    "experiment.tags": "**Etiquetas** para filtrar na página Comparar (ex.: `E1, otimizador`). Não afetam o treino.",
    "experiment.notes": "**Anotações** sobre a hipótese que esta rodada testa. Ajudam a lembrar o porquê depois.",

    # ------------------------------------------------------------ dados
    "data.dataset": "**Dataset** usado no treino e na validação. Crie ou inspecione na página Dataset.",
    "data.imgsz": "**Tamanho do lado da imagem na entrada da rede** (px). Maior = mais detalhe, melhor para "
                  "prédios pequenos, mas usa mais memória e treina mais devagar (o custo cresce com o quadrado "
                  "do tamanho). No RF-DETR precisa ser múltiplo de 24 (12 no Seg Nano), porque a imagem é "
                  "dividida em blocos (patches) e janelas. Padrão de cada variante: Nano 312, Small 384, "
                  "Medium 432, Large 504.",
    "data.fraction": "**Fração das imagens de treino usada.** 1,0 = todas. Use 0,2 a 0,5 para testes rápidos que "
                     "só comparam opções; o resultado absoluto fica pior, mas a ordem entre opções costuma se manter. "
                     "O sorteio usa a semente do experimento.",
    "data.workers": "**Processos que carregam as imagens** em paralelo (CPU). Mais workers deixam a GPU menos "
                    "ociosa, até o limite de núcleos do processador. Não muda o resultado, só a velocidade.",

    # ------------------------------------------------------------ modelo
    "model.family": "**Família de modelo / biblioteca.** Define quais opções ficam disponíveis (as que a "
                    "família não suporta aparecem desativadas). `dummy` não treina nada: serve para testar o app.",
    "model.variant": "**Arquitetura e tamanho.** `nano` é o menor e mais rápido; `small`, `medium` e `large` "
                     "costumam acertar mais e exigem mais memória e tempo. Os pesos pré-treinados (COCO) são "
                     "baixados para `weights/` no primeiro uso. Atenção: Nano e Small preveem **no máximo 100 "
                     "prédios por imagem**; Medium e Large, 200.",
    "model.pretrained": "**Partir de pesos pré-treinados** (aprendidos no COCO). Ligado é o padrão: a rede já "
                        "sabe reconhecer bordas, texturas e formas, então aprende prédios com bem menos dados. "
                        "Desligado = pesos aleatórios (igual à estratégia scratch).",
    "model.init_from": "**Começar dos pesos de uma rodada anterior** em vez dos pesos pré-treinados. Útil para "
                       "continuar um treino que foi bem, ou treinar mais a partir do melhor modelo. A rodada "
                       "precisa ter terminado.",
    "model.freeze": "**O que fica congelado** (não aprende) nas estratégias de uma etapa (`finetune`). "
                    "`backbone`: só a parte que extrai características fica fixa (no RF-DETR, o encoder DINOv2). "
                    "`backbone_neck`: só a camada de saída aprende. `layers`: você informa quantas camadas. "
                    "O RF-DETR aceita só `none` e `backbone`. Congelar treina mais rápido e protege o que o "
                    "modelo já sabe, mas limita a adaptação a imagens de satélite.",
    "model.freeze_layers": "**Quantas camadas iniciais congelar** quando `freeze = layers`. Para escolher pela "
                           "parte do modelo sem saber números, use `backbone` ou `backbone_neck`.",

    # ------------------------------------------------------------ treino
    "train.strategy": "**Estratégia de treino.** `finetune`: treina a rede toda a partir do pré-treino (padrão). "
                      "`feature_extraction`: congela o backbone e treina só a cabeça; rápido, bom com poucos dados. "
                      "`two_stage`: treina a cabeça primeiro e depois descongela tudo com LR menor; costuma ser o "
                      "mais estável. `scratch`: pesos aleatórios; precisa de muitos dados. `custom`: você define "
                      "as etapas na tabela abaixo.",
    "train.epochs": "**Épocas** = quantas vezes o modelo vê todas as imagens de treino (no total, somando as "
                    "etapas). Poucas: o modelo não aprende tudo. Muitas: começa a decorar o treino (overfitting) "
                    "e piora na validação; o early stopping (patience) protege disso.",
    "train.head_epochs": "**two_stage: épocas da 1ª etapa**, em que só a cabeça treina. O restante das épocas "
                         "vai para a 2ª etapa, com tudo descongelado.",
    "train.unfreeze_lr_ratio": "**two_stage: LR da 2ª etapa** = LR do otimizador × este valor. Um LR menor "
                               "ajusta o backbone com cuidado, sem apagar o que o pré-treino ensinou.",
    "train.stages": "**custom: etapas executadas em ordem**, cada uma começando do melhor checkpoint da anterior.",
    "train.batch": "**Imagens por lote.** Lotes maiores dão gradientes mais estáveis e treinam mais rápido, mas "
                   "usam mais memória da GPU. Se faltar memória (erro CUDA out of memory), diminua e compense "
                   "com `grad_accum`.",
    "train.grad_accum": "**Acumular gradientes** de N lotes antes de ajustar os pesos. Simula um lote N vezes "
                        "maior sem usar mais memória. O ajuste automático de lote do RF-DETR mira um lote efetivo "
                        "(batch × grad_accum) de 16. Vazio = padrão da biblioteca (1).",
    "train.amp": "**Precisão mista (fp16).** Faz parte das contas com números de 16 bits: treina mais rápido e "
                 "usa menos memória, quase sem perda de qualidade. Deixe ligado na GPU.",
    "train.patience": "**Early stopping:** para o treino se a validação não melhorar por N épocas seguidas. Evita "
                      "gastar tempo e piorar por overfitting. 0 = desligado.",
    "train.clip_grad": "**Gradient clipping:** limita o tamanho dos ajustes num passo. Evita que um lote "
                       "estranho desestabilize o treino. Vazio = padrão da biblioteca (0,1 no RF-DETR).",
    "train.device": "**Onde treinar.** `auto` usa a GPU se houver. `cpu` funciona, mas é dezenas de vezes mais "
                    "lento. `0`, `1`... escolhem a GPU quando há mais de uma.",

    # ------------------------------------------------------------ otimizador
    "optimizer.name": "**Otimizador:** a regra que transforma o erro em ajuste dos pesos. `AdamW`: padrão do "
                      "RF-DETR; ajusta o passo de cada peso sozinho e aplica o weight decay do jeito correto. "
                      "`Adam`: igual, com weight decay acoplado. `SGD`: simples, costuma generalizar bem, mas "
                      "precisa de LR bem maior. `NAdam`, `RAdam`, `Adamax`, `RMSprop`: variações.",
    "optimizer.lr": "**Learning rate:** o tamanho do passo de cada ajuste. É o parâmetro que mais influencia o "
                    "treino. Alto demais: a perda oscila ou explode. Baixo demais: aprende muito devagar. No "
                    "RF-DETR com AdamW, o padrão é 1e-4. Teste 3 valores ao comparar otimizadores.",
    "optimizer.lr_backbone_ratio": "**LR do backbone em relação ao LR principal** (ex.: 0,1 = dez vezes menor). "
                                   "Ajusta o backbone com mais cuidado que a cabeça. No RF-DETR vira o "
                                   "`lr_encoder`. Vazio = mesma proporção dos padrões da biblioteca (1,5×).",
    "optimizer.momentum": "**Momentum** (só SGD e RMSprop): quanto do passo anterior é mantido. Suaviza o "
                          "caminho e acelera em direções consistentes. Valores típicos: 0,9 a 0,95.",
    "optimizer.weight_decay": "**Weight decay:** puxa os pesos para perto de zero a cada passo. É uma "
                              "regularização: reduz o overfitting. Alto demais impede o modelo de aprender.",

    # ------------------------------------------------------------ scheduler
    "scheduler.type": "**Como o LR cai ao longo do treino.** `step`: fica constante e cai 10× de uma vez na "
                      "época `step_epoch` (padrão do RF-DETR). `cosine`: cai devagar no início e no fim, mais "
                      "rápido no meio, até o LR final. Passos menores no fim refinam o modelo.",
    "scheduler.final_lr_ratio": "**cosine: LR no fim do treino** = LR inicial × este valor (ex.: 0,01 = cem vezes "
                                "menor; 0 = termina em zero).",
    "scheduler.step_epoch": "**step: época em que o LR cai 10×.** Vazio = padrão da biblioteca (100), que em "
                            "treinos curtos significa LR constante. Algo como 2/3 das épocas é um bom começo.",
    "scheduler.warmup_epochs": "**Warmup:** nas primeiras épocas o LR começa baixo e sobe até o valor escolhido. "
                               "Evita ajustes bruscos enquanto a cabeça nova ainda é aleatória. 0 = sem warmup.",

    # ------------------------------------------------------------ augmentation
    "augment.fliplr": "**Chance de espelhar na horizontal.** Em vista de cima não existe \"lado certo\", então "
                      "costuma ajudar sem custo.",
    "augment.flipud": "**Chance de espelhar na vertical.** Mesmo raciocínio: imagens de satélite não têm "
                      "\"para cima\".",
    "augment.rot90": "**Chance de girar 90°, 180° ou 270°.** Em vista de cima, prédios aparecem em qualquer "
                     "orientação, e girar em ângulo reto não cria cantos vazios.",
    "augment.degrees": "**Rotação aleatória máxima** (graus), aplicada com chance 0,5. Ensina orientações "
                       "intermediárias, mas ângulos não retos criam cantos vazios. 0 = desligada.",
    "augment.brightness": "**Variação máxima de brilho** (ex.: 0,15 = ±15%). Prepara para horários, sombras e "
                          "condições de luz diferentes.",
    "augment.contrast": "**Variação máxima de contraste.** Prepara para imagens mais ou menos \"lavadas\".",
    "augment.color_p": "**Chance de aplicar** a variação de brilho e contraste em cada imagem.",
    "augment.multi_scale": "**Multi-escala:** a cada lote o RF-DETR sorteia um tamanho de imagem próximo de "
                           "`imgsz`. Ajuda com prédios de tamanhos variados; desligue para treinar sempre no "
                           "mesmo tamanho (mais rápido e previsível).",

    # ------------------------------------------------------------ avaliação
    "eval.conf": "**Confiança mínima** para uma previsão entrar no cálculo do Mask AP. Deixe baixa (0,001): o AP "
                 "já considera a ordem das notas, e cortar cedo esconde acertos de baixa confiança.",
    "eval.max_det": "**Máximo de prédios por imagem** no cálculo do AP. Precisa ser maior que o número real em "
                    "áreas densas, ou prédios ficam de fora (e o AP cai). O próprio modelo também tem um teto: "
                    "100 no RF-DETR-Seg Nano/Small, 200 no Medium/Large.",

    # ------------------------------------------------------------ export
    "export.enabled": "**Exportar para ONNX** ao fim do treino. O ONNX é o formato exigido na entrega.",
    "export.eval_onnx": "**Recalcular o Mask AP com o modelo ONNX.** Confirma que a exportação não perdeu "
                        "qualidade; o ONNX é o que será avaliado pelos organizadores.",
    "export.opset": "**Versão do opset ONNX** (conjunto de operações). Vazio = padrão da biblioteca (17). Mude só "
                    "se o ambiente de execução exigir uma versão específica.",
    "export.dynamic": "**Lote dinâmico.** Permite rodar várias imagens de uma vez no ONNX. O tamanho da imagem "
                      "continua fixo (= `imgsz`).",

    # ------------------------------------------------------------ etapas (custom)
    "stage.name": "Nome curto da etapa (aparece no progresso e nas curvas).",
    "stage.epochs": "Épocas desta etapa.",
    "stage.freeze": "O que fica congelado nesta etapa (no RF-DETR: none ou backbone).",
    "stage.freeze_layers": "Nº de camadas congeladas, só quando freeze = layers.",
    "stage.lr": "LR desta etapa. Vazio = LR do otimizador.",
    "stage.warmup_epochs": "Warmup desta etapa. Vazio = o do scheduler. Em etapas que continuam de outra, 0 "
                           "costuma ser melhor.",
}

OPTION_HELP = {
    "train.strategy": {
        "finetune": "Treina a rede toda a partir dos pesos pré-treinados.",
        "feature_extraction": "Backbone congelado; só a cabeça aprende.",
        "two_stage": "Cabeça primeiro, depois tudo descongelado com LR menor.",
        "scratch": "Pesos aleatórios, sem pré-treino.",
        "custom": "Etapas definidas por você.",
    },
    "model.freeze": {
        "none": "nada congelado",
        "backbone": "backbone congelado",
        "backbone_neck": "tudo congelado, exceto a saída",
        "layers": "nº de camadas informado",
    },
}

# Rótulos das opções nas listas de seleção.
OPTION_LABELS = {
    "train.strategy": {
        "finetune": "finetune — rede toda",
        "feature_extraction": "feature_extraction — só a cabeça",
        "two_stage": "two_stage — cabeça, depois tudo",
        "scratch": "scratch — do zero",
        "custom": "custom — etapas manuais",
    },
    "model.freeze": {
        "none": "none — nada congelado",
        "backbone": "backbone — congela o backbone",
        "backbone_neck": "backbone_neck — só a saída aprende",
        "layers": "layers — nº de camadas",
    },
}

# Valores fixos oferecidos em listas para campos numéricos/texto (o valor atual sempre entra na lista).
FIXED_OPTIONS = {
    "data.imgsz": [312, 384, 432, 480, 504, 576, 624, 720, 768, 864, 1008],
    "export.opset": [None, 13, 14, 15, 16, 17, 18, 19, 20],
    "train.grad_accum": [None, 1, 2, 4, 8, 16],
}


def help_for(path: str, fallback: str = "", family: str | None = None) -> str:
    """Texto do "?" de um campo. Campos options.* vêm da família (mapper42/families/<família>.py)."""
    if path.startswith("options.") and family is not None:
        from ..families import FAMILIES
        spec = FAMILIES.get(family)
        if spec is not None:
            return spec.help.get(path, fallback)
    return HELP.get(path, fallback)
