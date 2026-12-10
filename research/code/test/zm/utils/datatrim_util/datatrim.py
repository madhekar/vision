import os
import getpass
from utils.config_util import config
import streamlit as st  
import altair as alt 
from utils.util import adddata_util as adu
from streamlit_tree_select import tree_select
from utils.util import model_util as mu
from utils.util import storage_stat as ss

colors = ["#BAC095", "#636B2F"]
def get_path_as_dict(path):
    nodes = []
    nodes.append(adu.path_dict(path))
    return nodes

#@st.fragment
def display_folder_tree(nodes):
    con = st.sidebar.container(height=500, border=False)
    with con:
        return_select = tree_select(nodes, no_cascade=True) 
    display_folder_stats(return_select["checked"])    

    exp = st.sidebar.expander(label="Review List of Folders To Trim")  # container(height=500)
    with exp:
        for e in return_select["checked"]:
            e0 = e.split("@@")[0]
            st.write(e0)
        return return_select['checked']

def display_folder_stats(flist):
    row_size = 4
    page =1 
    batch_size = 12
    batch = flist[(page - 1) * batch_size : page * batch_size]
    grid = st.columns(row_size, gap="small", vertical_alignment="top")
    col = 0
    #st.cache_resource
    for df in batch:
        with grid[col]:
            folder = df.split("@@")[0]
            dfolder = folder.split("/")[-1]
            df = ss.extract_folder_stats(folder)
            df = df.reset_index(names="file_type")
            print('&&&', df.head())
            if not df.empty:
                # folder = df.split("@@")[0]
                # dfolder = folder.split("/")[-1]
                st.subheader(dfolder, divider='gray')
                ###

                base = ( alt.Chart(df).encode(
                y=alt.Y(
                    "file_type:N",
                    sort="-x",
                    title="File Type",
                    axis=alt.Axis(grid=True, gridColor="grey"),
                ),  # Sort descending by x-value
                color=alt.Color("file_type:N", scale=alt.Scale(scheme="dark2")),
                tooltip=["file_type", "count", "size"],
               )

                )

                # Bar chart for Size (MB)
                size_chart = base.mark_bar(opacity=0.7).encode(
                    x=alt.X("size:Q", axis=alt.Axis(grid=True, gridColor="grey"), title="Total Size MB"),
                    color=alt.Color("file_type:N", scale=alt.Scale(scheme="dark2")),
                )

                # Text labels for count on the bars
                text_count = size_chart.mark_text(
                    align="left",
                    baseline="middle",
                    dx=3,  # Nudges text to the right of the bar
                ).encode(x="size:Q", text="count:Q", color=alt.value("black"))

                # Combine the bar chart and text labels
                chart = size_chart + text_count
                st.altair_chart(chart, use_container_width=True)

        col = (col + 1) % row_size
    
def execute():
    (raw_data_path, input_image_path, input_txt_path, input_video_path, input_audio_path, image_size_limit) = config.dataload_config_load()

    '''
    select data source to trim data
        options_list = extract_user_raw_data_folders(raw_data_path)
        index_value = 0 if not st.session_state['user_source'].strip() else options_list.index(st.session_state["user_source"])
        user_source_selected = st.selectbox("data source folder", options=options_list,label_visibility="collapsed", index=index_value)
        st.session_state["user_source"] = user_source_selected
    ''' 
    source_list = []
    #source_list = get_external_devices(get_user())
    active_color = "#ACB987" #"#ECEBC5""#C5D4C8" 
    st.markdown(
        f""" 
            <style>
            div[data-baseweb="select"] > div {{
            background-color: {active_color};
            }}
            </style>
        """, unsafe_allow_html=True)
    source_list = ss.extract_user_raw_data_folders(raw_data_path)
    if len(source_list) > 0:
       index_value = 0 if not st.session_state['user_source'].strip() else source_list.index[st.session_state["user_source"]]
       ext = st.sidebar.selectbox(label="Select Source", options=source_list, label_visibility="collapsed", index=index_value)
       st.session_state["user_source"] = ext

    st.sidebar.caption("Check Folders To Trim")
    #placeholder = st.empty()

    data = get_path_as_dict( os.path.join(raw_data_path, ext))
    checked= display_folder_tree( data)
    btrim = st.sidebar.button(label="Trim Folders",use_container_width=True, type="primary") 
   
    if btrim:
        for rs in checked:
            fo = rs.split("@@")[0]
            st.info(fo)
            mu.remove_files_folders(fo)
            st.info(f'trimmed folder: {rs}')
            # data = get_path_as_dict(os.path.join(raw_data_path, ext))    
            # display_folder_tree(data)
            adu.path_dict.clear()

if __name__ == "__main__":
    execute()