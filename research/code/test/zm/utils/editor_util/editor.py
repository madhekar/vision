from collections import defaultdict

import streamlit as st
from math import ceil
import pandas as pd
import os
from pathlib import Path, PurePath
import folium as fl
from streamlit_folium import st_folium
from streamlit_folium import folium_static
from folium.plugins import FastMarkerCluster  #!!! to do
from utils.config_util import config
from utils.util import location_util as lu 
from utils.util import storage_stat as ss
import PIL
from PIL import Image, ImageFile, ImageOps
from utils.util import fast_parquet_util as fpu
from itertools import cycle

ImageFile.LOAD_TRUNCATED_IMAGES = True
PIL.Image.MAX_IMAGE_PIXELS = 933120000


"""
In Streamlit, you can clear elements from the screen and write new ones by using st.empty() as a placeholder that you can replace dynamically, 
or by utilizing st.session_state and st.rerun() to manage the application's flow and clear inputs. 

Method 1: Using st.empty() for Dynamic Replacement The st.empty() method creates a single container in your app that 
can be cleared and rewritten with new elements as needed, without affecting the rest of the page. 
Using st.empty() allows you to create a placeholder that can be updated with new content. 

Method 2: Using st.session_state and st.rerun() for full page control For managing the application's flow and state, especially for clearing 
inputs or forms, you can use st.session_state and st.rerun() to trigger a full page refresh. Clearing specific input widgets can be achieved by 
updating their values in st.session_state via a callback function. 
"""

user_device = st.empty()
def get_env():
    (rdp, smp, smf, mmp, mvmp, mmf, mmff, mmef, hlat, hlon, bsmx,rszp,dc,ds,dl) = config.editor_config_load()
    return (rdp, smp, smf, mmp, mvmp, mmf, mmff, mmef, hlat, hlon, bsmx, rszp,dc,ds,dl)

@st.cache_resource
def metadata_initialize(mmp,us,mmf):
       if os.path.exists(os.path.join(mmp, us, mmf)):
          df = pd.read_csv (os.path.join(mmp, us, mmf)) #('metadata.csv')
          df.set_index("SourceFile", inplace=True)
          return df
       else:
           print(f"metadata file not found for {us} in {mmp} folder.")
           return None

@st.cache_resource
def location_initialize(smp,user_source, smf):
    try:
        df = fpu.read_parquet_file(os.path.join(smp, user_source, smf))
        print(f'Locations: {df.head()}')
    except Exception as e:
        st.error(f"exception occured in loading location metadata: {smf} with exception: {e}")  
    return df    

def remove_initialization_on_device_change():
    print('----> enter remove state function')
    if 'makers' in st.session_state:
        del st.session_state['makers']
    if "updated_datetime_list" in st.session_state:
        del st.session_state["updated_datetime_list"]
    if "editor_audit_msg" in st.session_state:
        del st.session_state["editor_audit_msg"]
    if "df" in st.session_state:
        del st.session_state["df"]
    if "vdf" in st.session_state:
        del st.session_state["vdf"]
    if "df_loc" in st.session_state:
        del st.session_state["df_loc"]
    if "edited_image_attributes" in st.session_state:
        del st.session_state["edited_image_attributes"]
    if "edited_video_attributes" in st.session_state:
        del st.session_state["edited_video_attributes"]    


def initialize(smp, smf, mmp, mvmp, mmf, mmef, hlat, hlon, user_source, default_country, default_state, default_location):
    try:

        if "markers" not in st.session_state:
            st.session_state["markers"] = []

        # if "updated_location_list" not in st.session_state:
        #     st.session_state["updated_location_list"] = []

        if 'zoom' not in st.session_state:
            st.session_state['zoom'] =4

        if "updated_datetime_list" not in st.session_state:
            st.session_state["updated_datetime_list"] = []   

        if "editor_audit_msg" not in st.session_state:
            st.session_state["editor_audit_msg"] = []   
            
        if "df" not in st.session_state:
            df = metadata_initialize(mmp, user_source, mmf)
            st.session_state.df = df
        else:
            df = st.session_state.df

        if "vdf" not in st.session_state:
            vdf =  metadata_initialize(mvmp, user_source, mmf )    
            st.session_state.vdf = vdf
        else:
            vdf = st.session_state.vdf

        if "df_loc" not in st.session_state:
            df = location_initialize(smp, user_source, smf)
            st.session_state.df_loc = df
        else:
            df_loc = st.session_state.df_loc   

        if "edited_image_attributes" not in st.session_state:
            st.session_state["edited_image_attributes"] = pd.DataFrame(columns=('SourceFile', 'GPSLatitude', 'GPSLongitude', 'DateTimeOriginal'))     

        if "edited_video_attributes" not in st.session_state:
            st.session_state["edited_video_attributes"] = pd.DataFrame(columns=('SourceFile', 'GPSLatitude', 'GPSLongitude', 'CreateDate'))     

        if 'selectbox_option' not in st.session_state:
            st.session_state.selectbox_option = 0    

    except Exception as e:      
        st.error(f"Exception occurred in initializing Metadata Editor: {e}")

def clear_markers():
    st.session_state["markers"].clear()

def add_marker(lat, lon, label, url):
    #print(f'added marker at: {lat} : {lon}')
    marker = fl.Marker([lat, lon], popup=url, tooltip=label)
    st.session_state["markers"].append(marker)

#@st.fragment 
def update_latitude_longitude(image, latitude, longitude, name):
    #print(st.session_state.df.head())
    st.session_state.df.at[image, "GPSLatitude"] =latitude
    st.session_state.df.at[image, "GPSLongitude"] = longitude
    #lu.setGpsInfo(image, latitude, longitude)
    lu.set_gps_data(image, latitude, longitude)
    #lu.setImgMetadata(image, "","",name)

def update_video_latitude_longitude(vid_path, latitude, longitude, name):
    #print(st.session_state.df.head())
    st.session_state.vdf.at[vid_path, "GPSLatitude"] =latitude
    st.session_state.vdf.at[vid_path, "GPSLongitude"] = longitude
    lu.set_video_gps_title(vid_path, latitude, longitude, name)


#@st.fragment
def update_all_datetime_changes(image, col):
    #print(st.session_state.df.head())
    dt = st.session_state[f"{col}_{image}"]
    st.session_state.df.at[image, "DateTimeOriginal"] = dt
    lu.setImgMetadata(image, dt,"","")

def update_date_changes(video, col):
    dt = st.session_state[f"{col}_{video}"]
    st.session_state.vdf.at[video, "CreateDate"] = dt
    lu.set_video_date(video, dt)


def select_location_by_country_and_state(rdf,default_country, default_state, default_location):
    print(f"rdf: {rdf}")
    c_location_type, c_country, c_state = st.sidebar.columns([.13,.1,.1], gap="small")
    
    with c_location_type:
        is_public_location = st.selectbox('Type', options=('private','public','both'), placeholder="select location type")
        if is_public_location == 'private':
            rdf = rdf[rdf['name'].str.len() >  15]
        elif is_public_location == 'public':
            rdf = rdf[rdf["name"].str.len() <= 15]   
        else:
            pass 

    with c_country:
      c_values = list(rdf['country'].unique())
      default_c = c_values.index(default_country)
      selected_country = st.selectbox('Country', rdf['country'].unique(), index=default_c)

    with c_state:
        frdf = rdf[rdf["country"] == selected_country]
        s_frdf = frdf.sort_values(by="state")
        state_values = list(s_frdf["state"].unique())
        if default_state in state_values:
           default_state = state_values.index(default_state)
           selected_state = st.selectbox("State", state_values, index=default_state)
        else:   
           selected_state = st.selectbox("select state", state_values)

    # with c_location:
    ffrdf = frdf[frdf['state'] == selected_state]
    s_ffrdf = ffrdf.sort_values(by='name')
    loc_values = list(s_ffrdf['name'].unique())
    if default_location in loc_values:    
        default_loc = loc_values.index(default_location)
        selected_location = st.sidebar.selectbox('description', s_ffrdf['name'].unique(), index=default_loc)  
    else:
        selected_location = st.sidebar.selectbox('Description', s_ffrdf['name'].unique())      
    
    # with c_selected:
    #     #st.header(f"**{selected_country} :: {selected_state} :: {selected_location}**")
    st.sidebar.subheader(f"**{selected_country} :: {selected_state} :: {selected_location}**")
    return (s_ffrdf[s_ffrdf['name'] == selected_location].iloc[0])


def save_metadata( mmp, mmf, mmef):

    st.session_state.df.reset_index()
    st.session_state.df.to_csv(os.path.join(mmp, mmf), sep=",",index=True)

    if os.path.exists(mmp):
        st.session_state.edited_image_attributes.to_csv(os.path.join(mmp, mmef), mode='a', index=False, header=False)
    else:
        os.makedirs(mmp)
        st.session_state.edited_image_attributes.to_csv(os.path.join(mmp, mmef), index=False, header=False)   

    #st.session_state.edited_image_attributes = st.session_state.edited_image_attributes.head(0) ???

def save_video_metadata( mvmp, mmf, mmef):

    st.session_state.vdf.reset_index()
    st.session_state.vdf.to_csv(os.path.join(mvmp, mmf), sep=",",index=True)

    if os.path.exists(mvmp):
        st.session_state.edited_video_attributes.to_csv(os.path.join(mvmp, mmef), mode='a', index=False, header=False)
    else:
        os.makedirs(mvmp)
        st.session_state.edited_video_attributes.to_csv(os.path.join(mvmp, mmef), index=False, header=False)   

    #st.session_state.edited_image_attributes = st.session_state.edited_image_attributes.head(0) ???    

#@st.fragment
def showMap(hlat, hlon):
    with st.container(border=False):

        m = fl.Map(location=[hlat, hlon], zoom_start=st.session_state['zoom'], min_zoom=3, max_zoom=10)

        fg = fl.FeatureGroup(name="zesha")

        for marker in st.session_state["markers"]:
            fg.add_child(marker)

        m.add_child(fl.LatLngPopup())
        
        map = st_folium(m, width="100%", feature_group_to_add=fg)

        st.session_state['zoom'] = map['zoom']


#@st.cache_data
def group_paths_by_subfolder(paths: list[str]):
    groups = defaultdict(list)
    for raw_path in sorted(paths):
        p = Path(raw_path)

        groups[p.parent.name].append(str(p))
    return dict(groups)    

#@st.fragment
def editLocations(files, page, batch_size, row_size ,dc, ds, dl, modality="I"):        
    sindex = select_location_by_country_and_state(st.session_state.df_loc, dc, ds, dl)  

    batch = files[(page - 1) * batch_size : page * batch_size]
    grid = st.columns(row_size, gap="small", vertical_alignment="top")
    parent = ""
    #color_values = cycle(["#e6194B","#3cb44b","#4363d8","#ffe119","#911eb4"])
    col = 0
    
    clear_markers()
    
    lat, lon, dt, label = "","","",""
    for image in batch:

        with grid[col]:
            c1, c2 = st.columns([1.0, 1.0], gap="small", vertical_alignment="top")

            if modality == "I":
                #st.session_state.df.reset_index()
                lat = st.session_state.df.at[image, "GPSLatitude"]
                lon = st.session_state.df.at[image, "GPSLongitude"]
                dt = st.session_state.df.at[image, "DateTimeOriginal"]
                label = os.path.basename(image)
            else:
                #st.session_state.vdf.reset_index()
                lat = st.session_state.vdf.at[image, "GPSLatitude"]
                lon = st.session_state.vdf.at[image, "GPSLongitude"]
                dt = st.session_state.vdf.at[image, "CreateDate"]
                label = os.path.basename(image)    

            if lat != "-" and lon != '-':
                if modality == "I":
                   lat = round(float(st.session_state.df.at[image, "GPSLatitude"]), 6)
                   lon = round(float(st.session_state.df.at[image, "GPSLongitude"]), 6)
                else:
                   lat = round(float(st.session_state.vdf.at[image, "GPSLatitude"]), 6)
                   lon = round(float(st.session_state.vdf.at[image, "GPSLongitude"]), 6)

                c2.empty()
                c2.text_input(value=lat, label=f"Lat_{image}", label_visibility="collapsed")  
                c2.empty()
                c2.text_input(value=lon, label=f"Lon_{image}", label_visibility="collapsed") 
                c2.empty()
                if modality == "I":
                    c2.text_input(value=dt,label=f"dt_{image}", label_visibility="collapsed", on_change=update_all_datetime_changes, key=f"dt_{image}", args=(image, 'dt'))
                else:
                    c2.text_input(value=dt,label=f"dt_{image}", label_visibility="collapsed", on_change=update_date_changes, key=f"dt_{image}", args=(image, 'dt'))    
                add_marker(lat, lon, label, image)
            else:
                clk = c2.checkbox(label=f"location_{image}", label_visibility="collapsed")
                if clk:
                    if modality == "I":
                        update_latitude_longitude(image, sindex['latitude'], sindex['longitude'], sindex['name'])
                        n_row = pd.Series({"SourceFile": image, "GPSLatitude": sindex["latitude"], "GPSLongitude": sindex['longitude'], "DateTimeOriginal": dt, 'name': sindex['name']})
                        st.session_state.edited_image_attributes = pd.concat([st.session_state.edited_image_attributes, pd.DataFrame([n_row], columns=n_row.index)]).reset_index(drop=True)
                    else:
                        update_video_latitude_longitude(image, sindex['latitude'], sindex['longitude'], sindex['name'])    
                        n_row = pd.Series({"SourceFile": image, "GPSLatitude": sindex["latitude"], "GPSLongitude": sindex['longitude'], "CreateDate": dt, 'name': sindex['name']})
                        st.session_state.edited_video_attributes = pd.concat([st.session_state.edited_video_attributes, pd.DataFrame([n_row], columns=n_row.index)]).reset_index(drop=True)
                c2.text("")
                c2.text("")
                c2.text("")
                c2.text("")
                c2.text("")
                # r = c2.selectbox(label=f"location_{image}", label_visibility="collapsed",  options=st.session_state.df_loc.name.values, index=None, on_change=update_all_latlon())
                # if r:
                #     st.session_state["updated_location_list"].append((image, col, r))
                #c2.text_input(value=dt,label=f"dt_{image}", label_visibility="collapsed", on_change=update_all_datetime_changes, key=f"dt_{image}", args=(image, 'dt')) 
                if modality == "I":
                    c2.text_input(value=dt,label=f"dt_{image}", label_visibility="collapsed", on_change=update_all_datetime_changes, key=f"dt_{image}", args=(image, 'dt'))
                else:
                    c2.text_input(value=dt,label=f"dt_{image}", label_visibility="collapsed", on_change=update_date_changes, key=f"dt_{image}", args=(image, 'dt'))    
            if modality == "I":    
                st.markdown('<div class="responsive-img-container">', unsafe_allow_html=True)   # ---extrimental
                image = Image.open(image)  
                image.thumbnail((300,300), Image.Resampling.LANCZOS)
                #b_image = ImageOps.expand(image, border=3, fill=scolor)
                st.markdown("""<style> button[title="View fullscreen"] { display: none;}""", unsafe_allow_html=True,)
                c1.image(image, caption=label,use_column_width=True, output_format="JPG")
                st.markdown('</div>', unsafe_allow_html=True)  # ---extrimental
            else: 
                root, base = os.path.split(image)
                name, _ = os.path.splitext(base)

                thumbnail_name = name + ".png"
                thumbnail_img = os.path.join(root, "thumbnails", thumbnail_name)                
                if os.path.exists(thumbnail_img):
                    image = Image.open(thumbnail_img)
                    image.thumbnail((300,300), Image.Resampling.LANCZOS )
                    #b_image = ImageOps.expand(image, border=3, fill=scolor)
                    st.markdown("""<style> button[title="View fullscreen"] { display: none;}""", unsafe_allow_html=True,)
                    c1.image(image, caption=label, use_column_width=True, output_format="PNG")
                    st.markdown('</div>', unsafe_allow_html=True)  # ---extrimental
                else:
                    c1.write(label)   
            #st.divider()    

        col = (col + 1) % row_size


def execute():

    (rdp, smp, smf, mmp, mvmp, mmf, mmff, mmef, hlat, hlon, bsmx, rszp, dc, ds, dl) = get_env()
    modality = 'I'
    if 'global_user_source' not in st.session_state:
        st.session_state['global_user_source'] = ""

    '''
        source_list = extract_user_raw_data_folders(raw_data_path)
        index_value = 0 if not st.session_state['user_source'].strip() else options_list.index(st.session_state["user_source"])
        user_source_selected = st.selectbox("data source folder", options=options_list,label_visibility="collapsed", index=index_value)
        st.session_state["user_source"] = user_source_selected
    '''    

    st.sidebar.subheader("Storage Source", divider="gray")
    source_list = ss.extract_user_raw_data_folders(rdp)
    if len(source_list) > 0:
       index_value = 0 if st.session_state['user_source'] == "" else source_list.index(st.session_state["user_source"])
       user_source_selected = st.sidebar.selectbox("data source folder", options=ss.extract_user_raw_data_folders(rdp), label_visibility="collapsed", index=index_value)

       st.session_state["user_source"] = user_source_selected
       print(f"---->>> {user_source_selected} --- {st.session_state['user_source']}")

    #print('---->', user_source_selected)
    if st.session_state['global_user_source'] != user_source_selected:
        print(f"--->:{st.session_state['global_user_source']} : {user_source_selected}")
        st.session_state["global_user_source"] = user_source_selected
        #print(f"--->:{user_device} : {user_source_selected}")
        remove_initialization_on_device_change()

    show_missing = st.sidebar.checkbox(label='missing')

    mmfile = mmff if show_missing else mmf

    img_path = os.path.join(mmp, user_source_selected, mmfile)
    vid_path = os.path.join(mvmp, user_source_selected, mmfile)

    c1,c2 = st.sidebar.columns([1,1.7], gap="small")
    with c1:
        st.write("**Edit Options:**")
    with c2:    
        if os.path.exists(img_path) and os.path.exists(vid_path): 
           edit_choice = st.radio("Edit option:", ["image", "video"], horizontal=True, label_visibility="collapsed")
        elif os.path.exists(img_path) and not os.path.exists(vid_path):   
            edit_choice = st.radio("Edit option:", ["image"], horizontal=True, label_visibility="collapsed") 
    modality = "I" if edit_choice == "image" else "V"    

    initialize(smp, smf, mmp, mvmp, mmfile, mmef, hlat, hlon, user_source_selected, dc, ds, dl)
    
    if modality == "I":
        df = pd.read_csv(img_path) #['SourceFile']
        df.sort_values(by='DateTimeOriginal', ascending=True,inplace=True)
        #df.sort_values(by="SourceFile", key=lambda x: x.apply(lambda p: PurePath(p).parts)) #(x.str.count("/"), x.str.lower()), inplace=True)
        #df.sort_values(by="SourceFile", key=lambda col: col.map(lambda x: Path(x).parent.name), inplace=True)
        files = df['SourceFile']
    else:    
        print(f"video path--{vid_path}")
        if os.path.exists(vid_path):
            df = pd.read_csv(vid_path) #['SourceFile']
            df.sort_values(by="CreateDate", ascending=True, inplace=True)
            #df.sort_values(by="SourceFile", key=lambda col: col.map(lambda x: Path(x).parent.name), inplace=True)
            files = df['SourceFile']
        else:
            st.error(f"No video files exists for: {user_source_selected}")
            return    

    d = group_paths_by_subfolder(files)  
    folder_keys = list(d.keys())
    idx, val = st.sidebar.selectbox(label="select sub-folder", options=list(enumerate(folder_keys)), format_func=lambda x: f"{x[0]} - {x[1]}"  )
    st.session_state.selectbox_option = folder_keys.index(val)
    active_color = "#ACB987" #"#ECEBC5""#C5D4C8" 
    st.markdown(
        f""" 
            <style>
            div[data-baseweb="select"] > div {{
            background-color: {active_color};
            }}
            </style>
        """, unsafe_allow_html=True)
    files =  d[val]

    st.sidebar.subheader("Display Criteria",divider="gray")

    cb,cr,cp = st.sidebar.columns([1,1,1])
    with cb:
        batch_size = st.select_slider("Batch Size:", range(10,int(bsmx), 10))
    with cr:   
        row_size = st.select_slider("Row Size:", range(1, 10), value= int(rszp))   
        num_batches = ceil(len(files) / batch_size)
        #num_video_batches = ceil(len(video_files) / batch_size)
    with cp:   
        page = st.selectbox("Page Number:", range(1, num_batches + 1))
        #video_page = st.swlwctbox("vPage Number:", range(1, num_video_batches))


    if modality == "I":
        st.sidebar.subheader('Edited Images', divider="gray")
        config = {
            'SourceFile' : st.column_config.TextColumn('image', width='small', required=True),       
            'GPSLatitude' : st.column_config.NumberColumn('latitude', min_value=-90.0, max_value=90.0, required=True),
            'GPSLongitude' : st.column_config.NumberColumn('longitude',min_value=-180.0, max_value= 180.0, required=True),
            'DateTimeOriginal' : st.column_config.TextColumn('datetime', width="small", required=False)}
        
        st.session_state["edited_image_attributes"] = st.sidebar.data_editor(st.session_state["edited_image_attributes"], column_config=config, num_rows="dynamic", use_container_width=True, height=250, hide_index=True) #

        save_btn = st.sidebar.button(label="Save: Image Metadata",  use_container_width=True) 
        if save_btn:
            save_metadata(os.path.join(mmp, user_source_selected), mmf, mmef)
    else:
        st.sidebar.subheader('Edited Images', divider="gray")
        config = {
            'SourceFile' : st.column_config.TextColumn('image', width='small', required=True),      
            'GPSLatitude' : st.column_config.NumberColumn('latitude', min_value=-90.0, max_value=90.0, required=True),
            'GPSLongitude' : st.column_config.NumberColumn('longitude',min_value=-180.0, max_value= 180.0, required=True),
            'CreateDate' : st.column_config.TextColumn('datetime', width="small", required=False)}
        
        st.session_state["edited_video_attributes"] = st.sidebar.data_editor(st.session_state["edited_video_attributes"], column_config=config, num_rows="dynamic", use_container_width=True, height=350, hide_index=True) #

        save_btn = st.sidebar.button(label="Save: Video Metadata",  use_container_width=True) 
        if save_btn:
            save_video_metadata(os.path.join(mvmp, user_source_selected), mmf, mmef)

    # show world map with locations map
    showMap(hlat=hlat, hlon=hlon)

    
    # Location to Apply to many images
    st.subheader(f"**Edit Location and Date** index: ***{st.session_state.selectbox_option}***", divider='gray') 

    st.sidebar.subheader('Locations', divider='gray')

    if len(files) > 0:
       editLocations(files, page, batch_size, row_size, dc, ds, dl, modality)
    else:
       st.info(f'No missing metadata modalities found for {user_source_selected}!')    

if __name__ == "__main__":
    execute()