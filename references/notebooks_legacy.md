# Notebooks SLIC v5–v19, consolidado e final — registro de arquivamento

Os notebooks `SLIC_v5` … `SLIC_v19_fusoes*`, `SLIC_consolidado` e `SLIC_final` foram a fase
exploratória do SLIC. Eles ficam arquivados como histórico e **não** são fonte de resultados da
monografia: todo número citado no texto deve vir de `python -m tree_detection_cv.experiments`
(E0–E5), que registra hipóteses, regra de decisão, configurações, imagens, divisão
calibração/teste, versões e commit em `reports/experiments/<exp>/manifest.json`.

Este arquivo lista (1) os defeitos dos notebooks que afetam conclusões, com o módulo que os
substitui, e (2) as conclusões B, F e H do `SLIC_consolidado`, que precisam ser corrigidas.

## 1. Defeitos que afetam conclusões

| # | Defeito nos notebooks | Efeito | Substituído por |
|---|---|---|---|
| 1 | `load_ndvi` estica cada banda pelos percentis 2–98 da própria imagem (`normalize_band`) antes do Otsu, e o limiar é cortado em [0,2; 0,6] **nessas unidades esticadas**. | O limiar não tem significado físico nem é comparável entre imagens; em mata densa (uma classe só) o Otsu força duas classes e fragmenta o dossel. O gráfico "Threshold Otsu por imagem" do Exp F compara números em escalas diferentes. | `features.vegetation_mask` (`normalize=False`, NDVI físico) e o limiar do conjunto `pooled_threshold`; avaliado no **E1**. |
| 2 | `skimage.segmentation.slic` reescala a entrada para [0, 1] pelo mínimo/máximo **mascarado de cada imagem**. | A mesma `compactness` significa um compromisso cor/espaço diferente em cada imagem e em cada espaço de entrada (RGB, H, V, LAB): as comparações de entrada (Exp A, K) e de escala (Exp H, J) misturam o efeito da entrada com o da reescala. | `segmentation.superpixels.skimage_compactness` compensa a reescala; teste `test_superpixels` de equivalência. |
| 3 | `n_segments` fixo (300) para todas as imagens. | O tamanho médio do superpixel passa a depender da fração vegetada: ≈ 3 000 px em mata densa, ≈ 1 000 px em cena esparsa no mesmo recorte de 1 Mpx. | `SlicParams.target_area` (área-alvo por superpixel); escala escolhida no **E3**. |
| 4 | `rag_mean_color(rgb2lab(masked), segments)` com o fundo rotulado 0. | O fundo (preto, L* = 0) entra no grafo como uma região comum, vizinha de todas as bordas da máscara: segmentos escuros de sombra podem ser fundidos ao fundo. | `segmentation.fusion` ignora o rótulo 0 em todos os métodos (contrato testado em `test_fusion`). |
| 5 | Critério "número de candidatos no protocolo de área P2" ([2 000, 80 000] px) usado como medida de qualidade. | Mede quantos segmentos caem numa janela de área, não se são copas. Fundir reduz a contagem por construção; mudar `n` move a área média para dentro ou fora da janela. | Medidas sem GT validadas contra GT no sintético (**E0b**); IoU por copa no sintético (**E0a**). |
| 6 | Uma imagem por cena, sem separação entre a imagem usada para escolher o parâmetro e a usada para relatar. | Escolha e avaliação no mesmo dado: otimismo. | `experiments.splits`: calibração (1 por cena) escolhe; teste relata, com Friedman/Wilcoxon-Holm e IC bootstrap. |
| 7 | `crown_mask` com corte físico NDVI T = 0. | Mantém solo exposto (NDVI 0,1–0,2 nas nossas imagens). | Mantido só como referência no E1 (`NDVI/T=0 (crown)`), documentado em `test_vegetation_mask`. |
| 8 | NDVI do drone em uint8 lido como valor físico em alguns notebooks. | Escala errada; o mapeamento correto é `(v / 255) · 2 − 1`, e mesmo ele tem escala absoluta duvidosa (p95 da mata densa 0,45–0,62; p05 negativo). | `features.ndvi_mask.ensure_ndvi_float32`; limiares por imagem ou do conjunto em vez de cortes absolutos. |
| 9 | NDVI/NDRE usados sem registro sobre o RGB. | Deslocamento sistemático de ~1–3 px (dy < 0, dx > 0) entre RGB e multiespectral nas nossas imagens: a máscara NDVI corta as copas do RGB na borda. | `data.registration` (correlação de fase com proxies ExG e NGRDI); efeito medido no **E5** (`no_registration`). |
| 10 | Variáveis globais entre células (`df` do Exp F vem da "célula 9"; `REF_IMGS`, `NDVI_MAP`). | O resultado depende da ordem de execução; não é reprodutível a partir do arquivo. | Cada experimento é um módulo com `run`/`report`, cache por etapa e manifesto. |

## 2. Conclusões a corrigir

### Exp B — "o RAG `cut_threshold` é prejudicial em qualquer threshold"

**Como foi medido:** contagem de candidatos P2 após `cut_threshold` com limiares 1–20 (LAB), em
uma imagem por cena, com o fundo dentro do grafo (defeitos 4 e 5).

**O que se pode afirmar:** a contagem de segmentos na janela P2 cai quando há fusão — isso é
consequência da medida, não evidência de piora da segmentação. O efeito do fundo no grafo
contamina os limiares mais altos.

**Correção:** no dossel sintético com copas conhecidas (E0a), o RAG com limiar baixo (2–5 em LAB)
**melhora** o melhor IoU por copa em relação a não fundir; limiares altos (≥ 10) pioram, porque a
fusão por componentes conexos é transitiva e encadeia copas vizinhas de cor parecida. A frase
correta é: *o RAG por limiar é sensível ao limiar e transitivo; com limiar baixo melhora o
sintético, com limiar alto encadeia copas.* O valor nas imagens reais é decidido no E4.

### Exp F — "o merge antigo destrói 75–88% dos candidatos P2; hierarquia rua_e_mata > mata_esparsa > mata_densa"

**Como foi medido:** mesma contagem P2 com e sem merge, sobre o `df` global de outra célula
(defeitos 5 e 10); limiares Otsu em unidades esticadas (defeito 1).

**Correção:** "destruir candidatos" é a redução da contagem na janela de área, esperada de
qualquer fusão; não mede erro. A "hierarquia de cenas" ordena quantos segmentos de 2 000–80 000 px
cada cena produz, o que depende da fração vegetada e do tamanho das copas da cena, não da qualidade
da segmentação. As duas frases devem sair do texto; o que o texto pode dizer sobre cenas vem do E1
(fragmentação da máscara por cena) e do E4/E5 (descritivos e estabilidade por cena).

### Exp H — "n = 300 é o ponto ótimo global"

**Como foi medido:** contagem P2 e área do maior segmento para n ∈ {100, 200, 300, 800, 1000},
com `n_segments` fixo (defeitos 2, 3 e 5).

**Correção:** com n fixo num recorte de 1 Mpx, n = 300 leva a área média do superpixel para perto
do limite inferior da janela P2 (2 000 px) nas cenas densas; o "salto 100 → 300" é a área média
entrando na janela, e o "platô" depois é ela saindo pelo outro lado. Não há ótimo de escala
nessa medida. A escala passa a ser escolhida no E3 pela área-alvo, com o Global Score (Johnson &
Xie, 2011), cuja validade entre escalas é verificada no E0b, e com a curva ROC-LV (ESP, Drăguţ et
al., 2010) como diagnóstico.

## 3. O que se mantém

* A observação do Exp C/H de que um segmento muito grande pode existir já no SLIC bruto em mata
  densa continua válida como observação visual; a explicação (reescala por imagem, n fixo, máscara
  fragmentada pelo Otsu esticado) é a dos defeitos 1–3.
* A preferência por LAB sobre HSV (Exp A, K) é uma hipótese razoável, mas foi medida com os
  defeitos 2 e 5; ela é retestada no E2 (entradas com a mesma área-alvo, medidas em espaços fixos).
