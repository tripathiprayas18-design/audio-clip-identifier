import streamlit as st
import librosa
import librosa.display
import numpy as np
import pickle
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter
import pandas as pd

# PAGE CONFIGURATION
st.set_page_config(
    page_title="EE200 Audio Clip Identifier",
    page_icon="🎵",
    layout="wide"
)

# CUSTOM CSS
st.markdown("""
<style>

.stApp{
    background:linear-gradient(to bottom,#d8f3ff,#bde8ff);
}

.title{
    text-align:center;
    font-size:48px;
    font-weight:700;
    color:#003366;
}

.subtitle{
    text-align:center;
    font-size:24px;
    color:#004d80;
}

.author{
    text-align:center;
    font-size:18px;
    color:#004d80;
}

.box{
    background:white;
    padding:25px;
    border-radius:18px;
    box-shadow:0px 8px 20px rgba(0,0,0,0.15);
    margin-bottom:25px;
    color:#202020;
}

h1,h2,h3,h4,h5,h6{
    color:#003366 !important;
}

p{
    color:#222222 !important;
}

li{
    color:#222222 !important;
}

label{
    color:#003366 !important;
    font-weight:600;
}

[data-testid="stMetricValue"]{
    color:#003366;
    font-weight:bold;
}

[data-testid="stMetricLabel"]{
    color:#005580;
}

div[data-testid="stDataFrame"]{
    border-radius:12px;
    overflow:hidden;
}

button{
    border-radius:10px;
}


</style>
""",unsafe_allow_html=True)

# HEADER

st.markdown(
'<p class="title">🎵 EE200 Audio Clip Identifier</p>',
unsafe_allow_html=True
)

st.markdown(
'<p class="subtitle">Audio Fingerprinting Based Music Recognition System</p>',
unsafe_allow_html=True
)

st.markdown(
'<p class="author">Developed By : Prayas Tripathi & Aman</p>',
unsafe_allow_html=True
)

st.markdown("---")

# PROJECT OVERVIEW

st.markdown("""
<div class="box">

<h2>🎵 Project Overview</h2>

This application identifies uploaded audio clips using a
Shazam-inspired Audio Fingerprinting algorithm.

<b>Pipeline:</b>

<ul>

<li>🎼 Spectrogram Generation</li>

<li>⭐ Spectral Peak Detection</li>

<li>🔑 Fingerprint Creation</li>

<li>📚 Database Matching</li>

<li>🏆 Song Identification</li>

</ul>

</div>
""",unsafe_allow_html=True)

# LOAD DATABASE

@st.cache_resource

def load_database():
    with open("database_new.pkl","rb") as f:
        return pickle.load(f)

database=load_database()
# DATABASE STATISTICS

total_songs=len(database)

total_hashes=0

for song in database:
    total_hashes+=len(database[song])
average_hashes=int(total_hashes/total_songs)
st.subheader("📊 Database Statistics")
col1,col2,col3=st.columns(3)

with col1:
    st.metric(
        "Songs",
        total_songs
    )
with col2:
    st.metric(
        "Total Fingerprints",
        total_hashes
    )

with col3:

    st.metric(
        "Average / Song",
        average_hashes
    )

st.markdown("---")

# DATABASE LIBRARY

st.subheader("📚 Song Library")

library=[]
for song in sorted(database.keys()):
    library.append(
        [
            song.replace(".mp3",""),
            len(database[song])
        ]
    )

library=pd.DataFrame(
    library,
    columns=[
        "Song",
        "Fingerprints"
    ]
)

search=st.text_input(
"Search Song"
)

if search!="":

    library=library[
        library["Song"].str.contains(
            search,
            case=False
        )
    ]

st.dataframe(
    library,
    use_container_width=True,
    hide_index=True
)

st.markdown("---")

# AUDIO UPLOADER

st.subheader("🎵 Upload Query Audio")
uploaded=st.file_uploader(
"Upload WAV / MP3 / OGG",
type=["wav","mp3","ogg"]
)
if uploaded is not None:
    st.audio(uploaded)



def get_features(audio_file):

    y, sr = librosa.load(audio_file, sr=None)

    duration = len(y) / sr

    D = librosa.stft(
        y,
        n_fft=2048,
        hop_length=512
    )

    spec = np.abs(D)

    local_max = maximum_filter(
        spec,
        size=(20,20)
    )

    peaks = (spec == local_max)

    threshold = np.percentile(
        spec,
        95
    )

    peaks = peaks & (spec > threshold)

    freq_idx,time_idx = np.where(peaks)

    order = np.argsort(time_idx)

    time_idx = time_idx[order]
    freq_idx = freq_idx[order]

    points = list(zip(time_idx,freq_idx))

    hashes=[]

    for i in range(len(points)):

        t1,f1 = points[i]

        for j in range(i+1,min(i+6,len(points))):

            t2,f2 = points[j]

            dt=t2-t1

            hashes.append(
                (
                    np.uint16(f1),
                    np.uint16(f2),
                    np.uint16(dt)
                )
            )

    hashes=np.array(
        hashes,
        dtype=np.uint16
    )

    return(
        y,
        sr,
        duration,
        spec,
        freq_idx,
        time_idx,
        hashes
    )


def match_song(query_hashes):

    query_set=set(
        map(
            tuple,
            query_hashes
        )
    )

    best_song=None
    best_score=0

    scores={}

    for song in database:

        song_set=set(
            map(
                tuple,
                database[song]
            )
        )

        matches=len(
            query_set.intersection(song_set)
        )

        scores[song]=matches

        if matches>best_score:

            best_score=matches
            best_song=song

    return(
        best_song,
        best_score,
        scores
    )


if uploaded is not None:

    with st.spinner("Analyzing Audio..."):

        (
            y,
            sr,
            duration,
            spec,
            freq_idx,
            time_idx,
            hashes
        )=get_features(uploaded)

        (
            best_song,
            best_score,
            scores
        )=match_song(hashes)

    st.markdown("---")

    st.subheader("📋 Query Statistics")

    c1,c2,c3,c4=st.columns(4)

    with c1:

        st.metric(
            "Sampling Rate",
            f"{sr} Hz"
        )

    with c2:

        st.metric(
            "Duration",
            f"{duration:.2f} s"
        )

    with c3:

        st.metric(
            "Detected Peaks",
            len(freq_idx)
        )

    with c4:

        st.metric(
            "Fingerprints",
            len(hashes)
        )
        st.markdown("---")

    st.subheader("🎼 Spectrogram")

    fig1, ax = plt.subplots(figsize=(12,5))

    img = ax.imshow(
        np.log1p(spec),
        aspect="auto",
        origin="lower",
        cmap="magma"
    )

    fig1.colorbar(
        img,
        ax=ax
    )

    ax.set_xlabel("Time Frame")
    ax.set_ylabel("Frequency Bin")

    st.pyplot(fig1)



    st.markdown("---")

    st.subheader("⭐ Constellation Peak Map")

    fig2, ax = plt.subplots(figsize=(12,5))

    ax.scatter(
        time_idx,
        freq_idx,
        s=4
    )

    ax.set_xlabel("Time Frame")
    ax.set_ylabel("Frequency Bin")

    st.pyplot(fig2)



    st.markdown("---")

    st.subheader("🏆 Identification Result")

    if best_score < 15:

        st.error(
            "❌ No Match Found"
        )

    else:

        confidence=min(
            100,
            round(
                best_score/
                len(hashes)*100,
                2
            )
        )

        st.success(
            "Song Identified Successfully"
        )

        c1,c2,c3=st.columns(3)

        with c1:

            st.metric(
                "Song",
                best_song.replace(".mp3","")
            )

        with c2:

            st.metric(
                "Matched Fingerprints",
                best_score
            )

        with c3:

            st.metric(
                "Confidence",
                f"{confidence}%"
            )



    st.markdown("---")

    st.subheader("📈 Fingerprint Match Histogram")

    song_names=list(scores.keys())

    match_values=list(scores.values())

    order=np.argsort(match_values)[::-1]

    song_names=np.array(song_names)[order]

    match_values=np.array(match_values)[order]

    fig3,ax=plt.subplots(figsize=(12,6))

    ax.bar(
        range(len(song_names)),
        match_values
    )

    ax.set_xticks(
        range(len(song_names))
    )

    ax.set_xticklabels(
        [x.replace(".mp3","") for x in song_names],
        rotation=90,
        fontsize=8
    )

    ax.set_ylabel(
        "Matching Fingerprints"
    )

    ax.set_xlabel(
        "Songs in Database"
    )

    st.pyplot(fig3)



    st.markdown("---")

    st.success(
        "Analysis Completed Successfully ✅"
    )
st.markdown("---")

st.subheader("📊 Database Fingerprint Distribution")

song_names = []
fingerprints = []

for song in database:

    song_names.append(
        song.replace(".mp3","")
    )

    fingerprints.append(
        len(database[song])
    )

fig4, ax = plt.subplots(figsize=(12,5))

ax.bar(
    song_names,
    fingerprints
)

plt.xticks(
    rotation=90,
    fontsize=8
)

ax.set_ylabel(
    "Fingerprints"
)

st.pyplot(fig4)



st.markdown("---")

st.subheader("🏆 Top 10 Songs by Fingerprints")

top = sorted(

    zip(song_names,fingerprints),

    key=lambda x:x[1],

    reverse=True

)[:10]

import pandas as pd

df = pd.DataFrame(

    top,

    columns=[

        "Song",

        "Fingerprints"

    ]

)

st.dataframe(

    df,

    use_container_width=True,

    hide_index=True

)



st.markdown("---")

st.subheader("ℹ About this Project")

st.info("""

This application implements a Shazam-style
Audio Fingerprinting algorithm.

Pipeline:

• Audio Loading

• Spectrogram Generation using STFT

• Peak Detection

• Fingerprint Generation

• Database Matching

• Song Identification

The fingerprinting technique is robust to

✔ Moderate Noise

✔ Pitch Shift

✔ Time Stretch

The project was developed as part of the EE200 Course Project.

""")



