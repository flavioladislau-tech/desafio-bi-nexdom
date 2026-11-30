import pandas as pd
import numpy as np

def carregar_e_limpar_dados():
    print("="*60)
    print("1. CARREGANDO E HIGIENIZANDO AS BASES DA ANS...")
    print("="*60)

    # 1. Carregar CSVs (tratando separador brasileiro ';' e encoding)
    df_cadop = pd.read_csv('cadop.csv', sep=';', encoding='latin1', dtype=str)
    df_igr = pd.read_csv('igr.csv', sep=';', encoding='latin1', decimal=',')
    df_tr = pd.read_csv('tr.csv', sep=';', encoding='latin1', decimal=',')

    # Padronizar nomes das colunas (maiúsculas e sem espaços extras)
    df_cadop.columns = [c.strip().upper() for c in df_cadop.columns]
    df_igr.columns = [c.strip().upper() for c in df_igr.columns]
    df_tr.columns = [c.strip().upper() for c in df_tr.columns]

    # Função para padronizar Registro ANS (6 dígitos com zeros à esquerda)
    def normalizar_ans(val):
        nums = ''.join(filter(str.isdigit, str(val)))
        return nums.zfill(6) if nums else np.nan

    # Identificar automaticamente as colunas de identificador em cada base
    col_cadop_id = [c for c in df_cadop.columns if 'REG' in c or 'CD_OPERADORA' in c][0]
    col_igr_id = [c for c in df_igr.columns if 'REG' in c or 'CD_OPERADORA' in c][0]
    col_tr_id = [c for c in df_tr.columns if 'REG' in c or 'CD_OPERADORA' in c][0]

    df_cadop['REGISTRO_ANS'] = df_cadop[col_cadop_id].apply(normalizar_ans)
    df_igr['REGISTRO_ANS'] = df_igr[col_igr_id].apply(normalizar_ans)
    df_tr['REGISTRO_ANS'] = df_tr[col_tr_id].apply(normalizar_ans)

    # Identificar colunas de competência (ano/mês)
    col_comp_igr = [c for c in df_igr.columns if 'COMP' in c or 'MES' in c or 'PERIODO' in c][0]
    col_comp_tr = [c for c in df_tr.columns if 'COMP' in c or 'MES' in c or 'PERIODO' in c][0]

    df_igr['COMPETENCIA'] = df_igr[col_comp_igr].astype(str).str.replace(r'\D', '', regex=True).str[:6]
    df_tr['COMPETENCIA'] = df_tr[col_comp_tr].astype(str).str.replace(r'\D', '', regex=True).str[:6]

    # Identificar colunas de métricas numéricas
    col_igr_val = [c for c in df_igr.columns if 'IGR' in c or 'INDICE' in c][0]
    col_tr_val = [c for c in df_tr.columns if 'TR' in c or 'TAXA' in c or 'RESOLUTIVIDADE' in c][0]

    df_igr['VALOR_IGR'] = pd.to_numeric(df_igr[col_igr_val], errors='coerce')
    df_tr['VALOR_TR'] = pd.to_numeric(df_tr[col_tr_val], errors='coerce')

    print(f"-> Base CADOP: {len(df_cadop)} operadoras registradas")
    print(f"-> Base IGR: {len(df_igr)} linhas")
    print(f"-> Base TR:  {len(df_tr)} linhas")

    # Identificar dados cadastrais (Razão Social, Modalidade e Porte)
    col_razao = [c for c in df_cadop.columns if 'RAZAO' in c or 'NOME' in c][0]
    col_modalidade = [c for c in df_cadop.columns if 'MODALIDADE' in c][0]
    
    # Se existir coluna de porte ou beneficiários
    col_porte = [c for c in df_cadop.columns if 'PORTE' in c]
    colunas_sel = ['REGISTRO_ANS', col_razao, col_modalidade]
    if col_porte:
        colunas_sel.append(col_porte[0])

    df_cadop_clean = df_cadop[colunas_sel].drop_duplicates(subset=['REGISTRO_ANS'])
    df_cadop_clean.columns = ['REGISTRO_ANS', 'RAZAO_SOCIAL', 'MODALIDADE'] + (['PORTE'] if col_porte else [])

    # 2. Merge de IGR e TR pela chave composta (REGISTRO_ANS + COMPETENCIA)
    print("\n2. INTEGRANDO AS BASES (MERGE)...")
    df_metricas = pd.merge(
        df_igr[['REGISTRO_ANS', 'COMPETENCIA', 'VALOR_IGR']],
        df_tr[['REGISTRO_ANS', 'COMPETENCIA', 'VALOR_TR']],
        on=['REGISTRO_ANS', 'COMPETENCIA'],
        how='inner'
    )

    # 3. Cruzar com dados cadastrais
    df_consolidado = pd.merge(df_metricas, df_cadop_clean, on='REGISTRO_ANS', how='inner')
    df_consolidado = df_consolidado.dropna(subset=['VALOR_IGR', 'VALOR_TR', 'RAZAO_SOCIAL'])

    print(f"-> Base integrada final: {len(df_consolidado)} registros mensais válidos.")
    return df_consolidado


def calcular_analises(df):
    print("\n" + "="*60)
    print("3. EXECUTANDO AS 5 ANÁLISES OBRIGATÓRIAS")
    print("="*60)

    # Agrupar a média dos indicadores por operadora no período
    colunas_agrupamento = ['REGISTRO_ANS', 'RAZAO_SOCIAL', 'MODALIDADE']
    if 'PORTE' in df.columns:
        colunas_agrupamento.append('PORTE')

    op = df.groupby(colunas_agrupamento).agg({
        'VALOR_IGR': 'mean',
        'VALOR_TR': 'mean'
    }).reset_index()

    # -------------------------------------------------------------
    # ANÁLISE A: Score Combinado e Rankings (Melhores vs Piores)
    # -------------------------------------------------------------
    # Normalização:
    # IGR: quanto MENOR, melhor (inverte de 0 a 1)
    # TR: quanto MAIOR, melhor (direta de 0 a 1)
    min_igr, max_igr = op['VALOR_IGR'].min(), op['VALOR_IGR'].max()
    min_tr, max_tr = op['VALOR_TR'].min(), op['VALOR_TR'].max()

    op['IGR_NORM'] = 1 - ((op['VALOR_IGR'] - min_igr) / (max_igr - min_igr + 1e-6))
    op['TR_NORM'] = (op['VALOR_TR'] - min_tr) / (max_tr - min_tr + 1e-6)

    # Score ponderado de 0 a 100
    op['SCORE'] = (((op['IGR_NORM'] * 0.5) + (op['TR_NORM'] * 0.5)) * 100).round(2)
    op['VALOR_IGR'] = op['VALOR_IGR'].round(2)
    op['VALOR_TR'] = op['VALOR_TR'].round(2)

    top_melhores = op.sort_values(by='SCORE', ascending=False).head(5)
    top_piores = op.sort_values(by='SCORE', ascending=True).head(5)

    print("\n>>> ANÁLISE A: TOP 5 MELHORES OPERADORAS (Benchmark):")
    print(top_melhores[['REGISTRO_ANS', 'RAZAO_SOCIAL', 'MODALIDADE', 'VALOR_IGR', 'VALOR_TR', 'SCORE']].to_string(index=False))

    print("\n>>> ANÁLISE A: TOP 5 PIORES OPERADORAS (Risco Regulatório):")
    print(top_piores[['REGISTRO_ANS', 'RAZAO_SOCIAL', 'MODALIDADE', 'VALOR_IGR', 'VALOR_TR', 'SCORE']].to_string(index=False))

    # -------------------------------------------------------------
    # ANÁLISE B: Matriz de Correlação
    # -------------------------------------------------------------
    correlacao = op[['VALOR_IGR', 'VALOR_TR', 'SCORE']].corr(method='spearman')
    print("\n>>> ANÁLISE B: MATRIZ DE CORRELAÇÃO DE SPEARMAN:")
    print(correlacao.round(3))

    # -------------------------------------------------------------
    # ANÁLISE C: Identificação de Outliers e Quadrantes
    # -------------------------------------------------------------
    med_igr = op['VALOR_IGR'].median()
    med_tr = op['VALOR_TR'].median()

    def classificar_quadrante(r):
        if r['VALOR_IGR'] <= med_igr and r['VALOR_TR'] >= med_tr:
            return '1. Benchmark (Baixo IGR, Alta TR)'
        elif r['VALOR_IGR'] > med_igr and r['VALOR_TR'] < med_tr:
            return '2. Crítico / Risco ANS (Alto IGR, Baixa TR)'
        elif r['VALOR_IGR'] > med_igr and r['VALOR_TR'] >= med_tr:
            return '3. Resolutiva sob Demanda (Alto IGR, Alta TR)'
        else:
            return '4. Baixa Resolução / Pouca Demanda'

    op['QUADRANTE'] = op.apply(classificar_quadrante, axis=1)

    print("\n>>> ANÁLISE C: DISTRIBUIÇÃO DAS OPERADORAS POR QUADRANTES:")
    print(op['QUADRANTE'].value_counts())

    # Outliers estatísticos de IGR (Critério IQR 1.5)
    q1 = op['VALOR_IGR'].quantile(0.25)
    q3 = op['VALOR_IGR'].quantile(0.75)
    iqr = q3 - q1
    limite_outlier = q3 + 1.5 * iqr
    outliers_igr = op[op['VALOR_IGR'] > limite_outlier]
    print(f"\nOperadoras com IGR excessivo (Outliers > {limite_outlier:.2f}): {len(outliers_igr)} operadoras.")

    # -------------------------------------------------------------
    # ANÁLISE D: Evolução Temporal dos Indicadores
    # -------------------------------------------------------------
    temporal = df.groupby('COMPETENCIA').agg({
        'VALOR_IGR': 'mean',
        'VALOR_TR': 'mean'
    }).reset_index().sort_values('COMPETENCIA')

    print("\n>>> ANÁLISE D: EVOLUÇÃO TEMPORAL SETORIAL (Mês a Mês):")
    print(temporal.round(2).to_string(index=False))

    # -------------------------------------------------------------
    # ANÁLISE E: Comparação entre Modalidades (Segmentos)
    # -------------------------------------------------------------
    segmentos = op.groupby('MODALIDADE').agg({
        'VALOR_IGR': 'median',
        'VALOR_TR': 'median',
        'SCORE': 'mean',
        'REGISTRO_ANS': 'count'
    }).reset_index().rename(columns={'REGISTRO_ANS': 'QTD_OPERADORAS'})

    print("\n>>> ANÁLISE E: DESEMPENHO POR MODALIDADE (SEGMENTO):")
    print(segmentos.sort_values(by='SCORE', ascending=False).round(2).to_string(index=False))

    # Salvar base consolidada em CSV para posterior uso no dashboard
    op.to_csv('operadoras_analisadas.csv', index=False, sep=';', encoding='utf-8-sig')
    print("\n" + "="*60)
    print(" BASE TRATADA SALVA COM SUCESSO: 'operadoras_analisadas.csv'")
    print("="*60)

if __name__ == '__main__':
    dados = carregar_e_limpar_dados()
    calcular_analises(dados)
