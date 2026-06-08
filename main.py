import io
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import linear_sum_assignment


def hungarian_method(cost_mtx, worker=None, task=None):
  cost = np.array(cost_mtx)
  row_index, col_index = linear_sum_assignment(cost)

  assignment_result = {}
  total_cost = 0

  for b, k in zip(row_index, col_index):
    w = worker[b] if worker else f'Worker-{b + 1}'
    t = task[k] if task else f'Task-{k + 1}'

    assignment_result[w] = t
    total_cost += cost[b][k]

  st.session_state['assignment_result'] = assignment_result
  st.session_state['total_cost'] = total_cost


def download_csv(df):
  return df.to_csv(index=False).encode('utf-8')


def download_xlsx(df):
  output = io.BytesIO()
  with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
    df.to_excel(writer, index=False, sheet_name='result')

  processed_data = output.getvalue()
  return processed_data


# -------------------------------------------------------
# Dashboard
# -------------------------------------------------------
st.set_page_config(page_title='Hungarian Calculator', layout='centered')
st.title('Hungarian Calculator')

def clear_state():
  if 'assignment_result' in st.session_state:
    del st.session_state['assignment_result']
  if 'total_cost' in st.session_state:
    del st.session_state['total_cost']

uploaded_file = st.file_uploader(
  'Upload your file (.csv / .xlsx)', 
  type=['csv', 'xlsx'], 
  accept_multiple_files=False,
  on_change=clear_state
)

if uploaded_file is not None:
  file_name = uploaded_file.name
  ext = ''
  try:
    if file_name.endswith('.csv'):
      df = pd.read_csv(uploaded_file, index_col=0)
      ext = 'csv'
    elif file_name.endswith('.xlsx'):
      df = pd.read_excel(uploaded_file, index_col=0, engine='openpyxl')
      ext = 'xlsx'

    st.dataframe(df)

    worker_list = df.index.tolist()
    task_list = df.columns.tolist()
    data_array = df.to_numpy()

    col1, col2, col3 = st.columns(3)
    with col3:
      st.button(
        'Calculate with Hungarian',
        type='primary',
        on_click=hungarian_method,
        args=(data_array, worker_list, task_list),
        use_container_width=True,
      )

    result_exist = (
      'assignment_result' in st.session_state and 'total_cost' in st.session_state
    )

    if result_exist:
      st.subheader('Calculation Result')

      assignment_result = st.session_state['assignment_result']
      w = list(assignment_result.keys())
      t = list(assignment_result.values())

      df_result = pd.DataFrame({'Worker': w, 'Task': t})
      st.dataframe(df_result)

      col1, col2, col3, col4 = st.columns(4)
      exported = download_csv(df_result) if ext == 'csv' else download_xlsx(df_result)
      with col3:
        st.download_button(
          label='Export to CSV',
          data=exported,
          mime='text/csv',
          file_name='result.csv',
          use_container_width=True,
        )
      with col4:
        st.download_button(
          label='Export to XLSx',
          data=exported,
          mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
          file_name='result.xlsx',
          use_container_width=True,
        )

  except Exception as e:
    st.error(f'Error reading file: {e}')
