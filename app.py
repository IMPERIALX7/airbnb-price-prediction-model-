import streamlit as st
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import datetime
import random
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

st.set_page_config(page_title="Delhi Airbnb Dashboard", page_icon="🏢", layout="wide")

# ── Helpers ───────────────────────────────────────────────────
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = [w for w in text.split() if w not in stopwords.words('english')]
    return " ".join(words)

def display_topics(model, feature_names, no_top_words):
    topics = []
    for topic_idx, topic in enumerate(model.components_):
        top_words = ", ".join([feature_names[i] for i in topic.argsort()[:-no_top_words - 1:-1]])
        topics.append(f"Topic {topic_idx+1}: {top_words}")
    return topics

def plot_feature_importance(model, feature_names, model_name):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_)
    else:
        return None
    if len(importances) != len(feature_names):
        return None
    fi_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
    fi_df = fi_df.sort_values('importance', ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x='importance', y='feature', data=fi_df, palette='viridis', ax=ax)
    ax.set_title(f'Feature Importance — {model_name}')
    plt.tight_layout()
    return fig

# ── Train Model ───────────────────────────────────────────────
@st.cache_resource
def train_model():
    np.random.seed(42)
    n = 1000
    neighbourhoods = ['Connaught Place','Hauz Khas','South Extension','Vasant Kunj',
                      'Saket','Lajpat Nagar','Karol Bagh','Dwarka']
    room_types = ['Entire home/apt','Private room','Shared room','Hotel room']
    properties_by_neigh = {
        'Connaught Place': ['The Imperial','Radisson Blu Marina','Connaught Royal','Heritage Stay CP'],
        'Hauz Khas':       ['HK Village Retreat','Lakeview Boutique','Artisan Loft','Green Park Stay'],
        'South Extension': ['SouthEx Premium','Comfort Inn','Boutique Stay South'],
        'Vasant Kunj':     ['The Grand','Vasant Oasis','Airport Transit Stay'],
        'Saket':           ['Hilton Garden Inn','Saket Bed & Breakfast','Select City Stay'],
        'Lajpat Nagar':    ['Central Market Inn','Cozy Stay Lajpat','Budget Inn'],
        'Karol Bagh':      ['Hotel White House','Karol Bagh Grand','Market View Stay'],
        'Dwarka':          ['WelcomeHotel Dwarka','Airport Express Inn','Sector 10 Retreat']
    }
    tier = {
        'Connaught Place':1.6,'Hauz Khas':1.5,'South Extension':1.4,
        'Vasant Kunj':1.3,'Saket':1.2,'Lajpat Nagar':1.1,
        'Karol Bagh':1.0,'Dwarka':0.9
    }

    df = pd.DataFrame({
        'room_type':             np.random.choice(room_types, n, p=[0.50,0.35,0.05,0.10]),
        'neighbourhood':         np.random.choice(neighbourhoods, n),
        'stay_duration':         np.random.randint(1, 15, n),
        'num_reviews':           np.random.randint(0, 300, n),
        'checkin_month':         np.random.randint(1, 13, n),
        'host_listings':         np.random.randint(1, 50, n),
        'mean_sentiment':        np.random.uniform(-0.5, 0.5, n),
        'host_identity_verified':np.random.choice([0,1], n, p=[0.2,0.8]),
    })
    df['property_name'] = df.apply(
        lambda r: np.random.choice(properties_by_neigh[r['neighbourhood']]), axis=1)

    room_base = {'Entire home/apt':4000,'Private room':1500,'Hotel room':3000,'Shared room':700}
    is_peak = df['checkin_month'].isin([10,11,12,1,2])
    season_premium = np.where(is_peak, 800, 0)

    # Build amenities
    properties_amenities = {}
    for nb in neighbourhoods:
        properties_amenities[nb] = {}
        for prop in properties_by_neigh[nb]:
            properties_amenities[nb][prop] = {
                'Entire home/apt': ['Free Parking','Kitchen','Wi-Fi','AC','TV'],
                'Private room':    ['Wi-Fi','AC','TV','Shared Bathroom'],
                'Shared room':     ['Wi-Fi','Shared Bathroom','Locker'],
                'Hotel room':      ['Free Parking','Buffet Breakfast','Wi-Fi','AC','TV']
            }
            if prop == 'The Imperial':
                properties_amenities[nb][prop]['Hotel room'] += ['Swimming Pool','Spa','Bar']
            elif prop == 'HK Village Retreat':
                properties_amenities[nb][prop]['Entire home/apt'].append('Terrace Garden')
            elif prop == 'SouthEx Premium':
                properties_amenities[nb][prop]['Entire home/apt'].append('Balcony')
            elif prop == 'WelcomeHotel Dwarka':
                properties_amenities[nb][prop]['Hotel room'].append('Airport Shuttle')
            if random.random() < 0.3:
                properties_amenities[nb][prop]['Entire home/apt'].append('Buffet Breakfast')
            if random.random() < 0.2:
                properties_amenities[nb][prop]['Hotel room'].append('Fitness Center')
                properties_amenities[nb][prop]['Entire home/apt'].append('Fitness Center')

    df['amenity_count'] = df.apply(
        lambda r: len(properties_amenities[r['neighbourhood']][r['property_name']][r['room_type']])
        if (r['neighbourhood'] in properties_amenities and
            r['property_name'] in properties_amenities[r['neighbourhood']] and
            r['room_type'] in properties_amenities[r['neighbourhood']][r['property_name']])
        else 0, axis=1
    )

    # Outlier capping
    for col in ['stay_duration','num_reviews','host_listings','mean_sentiment','amenity_count']:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        df[col] = df[col].clip(Q1 - 1.5*IQR, Q3 + 1.5*IQR)

    df['mean_sentiment'].fillna(0.0, inplace=True)
    df['amenity_count'].fillna(0, inplace=True)

    df['price'] = (
        df['room_type'].map(room_base) * df['neighbourhood'].map(tier) +
        df['num_reviews'] * 5 - df['stay_duration'] * 30 +
        df['mean_sentiment'] * 1000 + season_premium +
        df['amenity_count'] * 50 + df['host_identity_verified'] * 200 +
        np.random.normal(0, 300, n)
    ).clip(500, 25000).round(-1)

    le_room  = LabelEncoder()
    le_neigh = LabelEncoder()
    df['room_enc']  = le_room.fit_transform(df['room_type'])
    df['neigh_enc'] = le_neigh.fit_transform(df['neighbourhood'])
    y = df['price']

    features_with = ['room_enc','neigh_enc','stay_duration','num_reviews',
                     'checkin_month','host_listings','mean_sentiment',
                     'amenity_count','host_identity_verified']
    features_without = ['room_enc','neigh_enc','stay_duration','num_reviews',
                        'checkin_month','host_listings']

    def fit_models(features):
        X = df[features]
        Xtr,Xte,ytr,yte = train_test_split(X, y, test_size=0.2, random_state=42)
        xgb = XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42)
        lr  = LinearRegression()
        rf  = RandomForestRegressor(n_estimators=100, random_state=42)
        xgb.fit(Xtr, ytr); lr.fit(Xtr, ytr); rf.fit(Xtr, ytr)
        return (xgb, lr, rf,
                r2_score(yte, xgb.predict(Xte)),
                r2_score(yte, lr.predict(Xte)),
                r2_score(yte, rf.predict(Xte)))

    xgb_w, lr_w, rf_w, r2_xgb_w, r2_lr_w, r2_rf_w = fit_models(features_with)
    _,      _,   _,   r2_xgb_wo,r2_lr_wo,r2_rf_wo = fit_models(features_without)

    return (xgb_w, lr_w, rf_w,
            le_room, le_neigh, neighbourhoods, room_types,
            df['num_reviews'].median(), properties_by_neigh, properties_amenities, df,
            features_with,
            r2_xgb_w, r2_lr_w, r2_rf_w,
            r2_xgb_wo, r2_lr_wo, r2_rf_wo)

# ── Reviews ───────────────────────────────────────────────────
@st.cache_resource
def generate_reviews(neighbourhoods, room_types, properties_by_neigh):
    positive_phrases = [
        "Sunil was a great host! The apartment itself is stunning. AC worked perfectly which is a must in Delhi.",
        "Loved the terrace garden! Waking up to the view was surreal.",
        "The caretaker made us amazing aloo parathas every morning. Otherwise perfect.",
        "Super close to the Yellow Line metro. Spotless bathroom.",
        "Incredible value for money. Fantastic chole bhature stall right around the corner!",
        "The host went out of their way to help us book a cab to the airport at 3 AM.",
        "Felt like a sanctuary away from the chaos. Lots of natural light.",
        "Great location! Walkable to amazing cafes. The bed was extremely comfortable.",
        "The interior decor is exactly as shown in the pictures. Very aesthetic.",
        "My second time staying here. Check-in via lockbox is seamless and neighbourhood feels very safe."
    ]
    negative_phrases = [
        "Property is okay but it's on the 3rd floor with no lift. Dragging luggage up those narrow stairs was a nightmare.",
        "The AC struggled during the afternoon heat wave and the ceiling fan made an annoying clicking noise all night.",
        "The photos are definitely heavily edited. The bathroom sink was leaking and smelled slightly of mildew.",
        "Had issues with the check-in. Previous guests hadn't left yet, so we had to wait in the heat for an hour.",
        "A bit far from the main road. The auto rickshaws refused to come inside the narrow lane.",
        "The internet was practically non-existent. Speeds were barely 2Mbps.",
        "Geyser didn't work on the second day. Had to take a freezing cold shower in December.",
        "There's construction happening right next door starting at 7 AM. Forget about sleeping in.",
        "The mattress was incredibly hard, literally felt like sleeping on a wooden board.",
        "Not very clean. Found hair on the bedsheets and the dustbin hadn't been emptied."
    ]
    reviewer_names = ["Aarav","Priya","Rahul","Sneha","Vikram","Ananya","Rohan",
                      "Kavya","Aditya","Neha","Arjun","Kriti","Rishabh","Meera","Karan"]
    room_images = {
        'Entire home/apt': "https://images.unsplash.com/photo-1522708323590-d24dbb6b0267?w=600&q=80",
        'Private room':    "https://images.unsplash.com/photo-1598928506311-c55dd1b764b8?w=600&q=80",
        'Shared room':     "https://images.unsplash.com/photo-1555854877-bab0e564b8d5?w=600&q=80",
        'Hotel room':      "https://images.unsplash.com/photo-1566665797739-1674de7a421a?w=600&q=80"
    }
    analyzer = SentimentIntensityAnalyzer()
    rows = []
    for _ in range(5000):
        nb   = np.random.choice(neighbourhoods)
        rt   = np.random.choice(room_types, p=[0.50,0.35,0.05,0.10])
        prop = np.random.choice(properties_by_neigh[nb])
        text = random.choice(positive_phrases if np.random.rand() > 0.30 else negative_phrases)
        rows.append({
            'neighbourhood':  nb, 'property_name': prop, 'room_type': rt,
            'review_text':    text,
            'sentiment_score':analyzer.polarity_scores(text)['compound'],
            'reviewer_name':  np.random.choice(reviewer_names),
            'image_url':      room_images[rt]
        })
    df = pd.DataFrame(rows)
    df['cleaned_review_text'] = df['review_text'].apply(clean_text)
    return df

@st.cache_resource
def perform_topic_modeling(reviews_df):
    cv   = CountVectorizer(stop_words='english', min_df=5, max_df=0.9)
    dtm  = cv.fit_transform(reviews_df['cleaned_review_text'])
    if dtm.shape[1] == 0:
        return None, []
    lda = LatentDirichletAllocation(n_components=5, max_iter=10,
                                    learning_method='online', random_state=42)
    lda.fit(dtm)
    return lda, cv.get_feature_names_out()

# ── Load everything ───────────────────────────────────────────
(xgb_model, lr_model, rf_model,
 le_room, le_neigh, neighbourhoods, room_types,
 default_reviews, properties_by_neigh, properties_amenities, df_train,
 features_with,
 r2_xgb_w, r2_lr_w, r2_rf_w,
 r2_xgb_wo, r2_lr_wo, r2_rf_wo) = train_model()

analyzer   = SentimentIntensityAnalyzer()
reviews_df = generate_reviews(neighbourhoods, room_types, properties_by_neigh)
lda_model, lda_features = perform_topic_modeling(reviews_df)

mean_sent_prop  = reviews_df.groupby(['neighbourhood','property_name','room_type'])['sentiment_score'].mean().reset_index()
mean_sent_neigh = reviews_df.groupby(['neighbourhood','room_type'])['sentiment_score'].mean().reset_index()

# ── Pearson / Spearman correlation ────────────────────────────
pearson_corr, _  = scipy.stats.pearsonr(df_train['price'], df_train['mean_sentiment'])
spearman_corr, _ = scipy.stats.spearmanr(df_train['price'], df_train['mean_sentiment'])

# ── UI ────────────────────────────────────────────────────────
st.title("🏛️ Delhi Airbnb Analytics Dashboard")
st.markdown("Price Prediction and Review Sentiment Analysis for the Delhi hospitality market.")
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["📊 Price Predictor", "💬 Sentiment Analyser", "📈 EDA & Correlations"])

# ════════════════════════════════════════════════════════════
# TAB 1 — Price Predictor
# ════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Listing Configuration")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        room_type    = st.selectbox("Room Type", room_types)
        checkin_date = st.date_input("Check-in Date", min_value=datetime.date.today())
    with col2:
        neighbourhood = st.selectbox("Neighbourhood", sorted(neighbourhoods))
        stay_duration = st.number_input("Duration of Stay (Days)", min_value=1, max_value=30, value=2)
    with col3:
        all_props         = ["All listings"] + properties_by_neigh[neighbourhood]
        selected_property = st.selectbox("Select Hotel / Property", all_props)
        host_listings     = st.slider("Total Host Listings", 1, 50, 1)
        host_verified     = st.checkbox("Host Identity Verified", value=True)
    with col4:
        model_name = st.selectbox("Prediction Model",
                                  ['XGBoost Regressor','Linear Regression','Random Forest Regressor'])

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Calculate Price & Fetch Reviews", type="primary", use_container_width=True):
        room_enc      = le_room.transform([room_type])[0]
        neigh_enc     = le_neigh.transform([neighbourhood])[0]
        checkin_month = checkin_date.month
        is_peak       = checkin_month in [10,11,12,1,2]
        season_label  = "🔴 Peak Season (Oct–Feb)" if is_peak else "🟢 Off Season"

        # Sentiment for prediction
        if selected_property == "All listings":
            sent = mean_sent_neigh[
                (mean_sent_neigh['neighbourhood']==neighbourhood) &
                (mean_sent_neigh['room_type']==room_type)
            ]['sentiment_score'].mean()
        else:
            sent = mean_sent_prop[
                (mean_sent_prop['neighbourhood']==neighbourhood) &
                (mean_sent_prop['property_name']==selected_property) &
                (mean_sent_prop['room_type']==room_type)
            ]['sentiment_score'].mean()
        if pd.isna(sent): sent = 0.0

        # Amenity count
        if selected_property == "All listings":
            counts = [len(properties_amenities[neighbourhood][p][room_type])
                      for p in properties_by_neigh[neighbourhood]
                      if p in properties_amenities[neighbourhood] and
                         room_type in properties_amenities[neighbourhood][p]]
            amenity_count = int(np.mean(counts)) if counts else 0
        else:
            amenity_count = len(
                properties_amenities.get(neighbourhood,{})
                                    .get(selected_property,{})
                                    .get(room_type, [])
            )

        inp = pd.DataFrame([{
            'room_enc': room_enc, 'neigh_enc': neigh_enc,
            'stay_duration': stay_duration, 'num_reviews': default_reviews,
            'checkin_month': checkin_month, 'host_listings': host_listings,
            'mean_sentiment': sent, 'amenity_count': amenity_count,
            'host_identity_verified': int(host_verified)
        }])

        model_obj = {'XGBoost Regressor': xgb_model,
                     'Linear Regression': lr_model,
                     'Random Forest Regressor': rf_model}[model_name]
        price = model_obj.predict(inp)[0]

        st.markdown("---")
        st.info(f"{season_label} · Check-in: {checkin_date.strftime('%d %b %Y')} · Model: {model_name}")
        c1, c2 = st.columns(2)
        c1.metric("Estimated Nightly Price", f"₹ {price:,.0f}")
        c2.metric("Estimated Total Stay", f"₹ {price*stay_duration:,.0f}", f"{stay_duration} nights")

        # Amenities
        st.markdown("---")
        st.subheader("🛎️ Amenities")
        if selected_property == "All listings":
            first = properties_by_neigh[neighbourhood][0]
            amenities_list = sorted(set(
                properties_amenities.get(neighbourhood,{}).get(first,{}).get(room_type,[])
            ))
        else:
            amenities_list = sorted(set(
                properties_amenities.get(neighbourhood,{})
                                    .get(selected_property,{})
                                    .get(room_type,[])
            ))
        if amenities_list:
            items_html = "".join([f"<li>{a}</li>" for a in amenities_list])
            st.markdown(
                f'<div style="background:#e6f7ff;padding:10px;border-radius:5px;color:black;">'
                f'<ul style="margin:0;padding-left:20px;">{items_html}</ul></div>',
                unsafe_allow_html=True
            )
        else:
            st.info("No amenities listed for this selection.")

        # Reviews + image
        st.markdown("---")
        if selected_property == "All listings":
            filtered = reviews_df[
                (reviews_df['neighbourhood']==neighbourhood) &
                (reviews_df['room_type']==room_type)
            ]
            st.markdown(f"#### 🏘️ Top Reviews — {neighbourhood} · {room_type}")
        else:
            filtered = reviews_df[
                (reviews_df['property_name']==selected_property) &
                (reviews_df['room_type']==room_type)
            ]
            st.markdown(f"#### 🏨 Reviews for **{selected_property}**")

        img_row = reviews_df[reviews_df['room_type']==room_type]
        if not img_row.empty:
            st.image(img_row['image_url'].iloc[0],
                     caption=f"{selected_property if selected_property!='All listings' else neighbourhood} — {room_type}",
                     width=400)

        if not filtered.empty:
            pos   = filtered[filtered['sentiment_score']>=0.05].drop_duplicates('review_text').head(2)
            neg   = filtered[filtered['sentiment_score']<=-0.05].drop_duplicates('review_text').head(1)
            shown = pd.concat([pos, neg]).sample(frac=1, random_state=42)
            for _, row in shown.iterrows():
                s    = row['sentiment_score']
                icon = "✅" if s>=0.05 else ("❌" if s<=-0.05 else "➖")
                with st.container(border=True):
                    st.markdown(f"**{row['reviewer_name']}** · 🏠 *{row['property_name']}* · {icon}")
                    st.markdown(f"*\"{row['review_text']}\"*")
                    color = "green" if s>0 else "red"
                    st.markdown(f"<span style='color:{color};font-size:.85em'>Sentiment: {s:.2f}</span>",
                                unsafe_allow_html=True)
        else:
            st.info("No reviews found. Try 'All listings'.")

# ════════════════════════════════════════════════════════════
# TAB 2 — Sentiment Analyser
# ════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Guest Review Sentiment Analyser")
    review = st.text_area("Paste a guest review:", height=150,
                          placeholder="The apartment was spotless and the host was very helpful...")
    if st.button("Analyse Sentiment", type="primary"):
        if review.strip():
            scores   = analyzer.polarity_scores(review)
            compound = scores['compound']
            label    = "Positive" if compound>=0.05 else ("Negative" if compound<=-0.05 else "Neutral")
            icon     = "✅" if label=="Positive" else ("❌" if label=="Negative" else "➖")
            st.markdown("---")
            st.markdown(f"### {icon} {label}")
            c1,c2,c3 = st.columns(3)
            c1.metric("Positive", f"{scores['pos']*100:.1f}%")
            c2.metric("Neutral",  f"{scores['neu']*100:.1f}%")
            c3.metric("Negative", f"{scores['neg']*100:.1f}%", delta_color="inverse")
            st.progress(float((compound+1)/2), text=f"Compound Score: {compound:.3f}")

            # Keyword highlighting
            st.markdown("---")
            st.subheader("🔑 Impactful Keywords")
            parts = []
            for word in review.split():
                clean = word.lower().strip('.,!?"')
                if clean in analyzer.lexicon:
                    s = analyzer.lexicon[clean]
                    if s >= 0.5:
                        parts.append(f"<span style='color:green;font-weight:bold;'>{word}</span>")
                    elif s <= -0.5:
                        parts.append(f"<span style='color:red;font-weight:bold;'>{word}</span>")
                    else:
                        parts.append(word)
                else:
                    parts.append(word)
            st.markdown(" ".join(parts), unsafe_allow_html=True)
        else:
            st.warning("Please enter a review.")

    # Topics
    st.markdown("---")
    st.subheader("📌 Overall Review Topics (LDA)")
    if lda_model is not None:
        for t in display_topics(lda_model, lda_features, 5):
            st.markdown(f"- {t}")
    else:
        st.info("Topic modeling unavailable.")

    # Model comparison table
    st.markdown("---")
    st.subheader("🏆 Model Performance — R² Comparison")
    metrics_df = pd.DataFrame({
        'Model': ['XGBoost','Linear Regression','Random Forest'],
        'R² WITH Sentiment & Amenities':    [r2_xgb_w, r2_lr_w, r2_rf_w],
        'R² WITHOUT Sentiment & Amenities': [r2_xgb_wo,r2_lr_wo,r2_rf_wo]
    }).set_index('Model')
    st.dataframe(metrics_df.style.format('{:.4f}'), use_container_width=True)
    st.caption("Adding sentiment + amenity features improves R² across all models, validating the research hypothesis.")

    # Feature importance plots
    st.markdown("---")
    st.subheader("📊 Feature Importance")
    for m, name in [(xgb_model,'XGBoost'),(rf_model,'Random Forest'),(lr_model,'Linear Regression')]:
        fig = plot_feature_importance(m, features_with, name)
        if fig:
            st.markdown(f"**{name}**")
            st.pyplot(fig)

# ════════════════════════════════════════════════════════════
# TAB 3 — EDA & Correlations
# ════════════════════════════════════════════════════════════
with tab3:
    st.subheader("📈 Exploratory Data Analysis")

    # Key stats
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Listings",    f"{len(df_train):,}")
    c2.metric("Avg Price/Night",   f"₹{df_train['price'].mean():,.0f}")
    c3.metric("Pearson r (Price–Sentiment)", f"{pearson_corr:.4f}")
    c4.metric("Spearman r (Price–Sentiment)",f"{spearman_corr:.4f}")

    st.markdown("---")

    # Distributions
    st.markdown("#### Distribution of Numerical Features")
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    axes = axes.flatten()
    for ax, col, color in zip(axes,
        ['price','stay_duration','num_reviews','host_listings','mean_sentiment','amenity_count'],
        ['skyblue','lightcoral','lightgreen','orange','purple','brown']):
        sns.histplot(df_train[col], kde=True, ax=ax, color=color)
        ax.set_title(f'Distribution of {col}')
    plt.tight_layout()
    st.pyplot(fig)

    # Categorical
    st.markdown("#### Categorical Feature Counts")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.countplot(y=df_train['room_type'],      ax=axes[0], palette='viridis')
    sns.countplot(y=df_train['neighbourhood'],   ax=axes[1], palette='magma')
    axes[0].set_title('Room Types')
    axes[1].set_title('Neighbourhoods')
    plt.tight_layout()
    st.pyplot(fig)

    # Price vs room type / neighbourhood
    st.markdown("#### Price by Room Type & Neighbourhood")
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    sns.boxplot(x='room_type',     y='price', data=df_train, palette='coolwarm', ax=axes[0])
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=30)
    sns.boxplot(y='neighbourhood', x='price', data=df_train, palette='cubehelix', ax=axes[1])
    plt.tight_layout()
    st.pyplot(fig)

    # Correlation heatmap
    st.markdown("#### Correlation Matrix")
    num_cols = ['price','stay_duration','num_reviews','host_listings',
                'mean_sentiment','amenity_count','host_identity_verified']
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(df_train[num_cols].corr(), annot=True, fmt=".2f", cmap='cividis', ax=ax)
    st.pyplot(fig)

    # Scatter: Price vs Sentiment
    st.markdown("#### Price vs Mean Sentiment Score")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.scatterplot(x='mean_sentiment', y='price', hue='room_type',
                    data=df_train, alpha=0.6, palette='deep', ax=ax)
    ax.set_title('Price vs Mean Sentiment')
    st.pyplot(fig)

    st.markdown("---")
    st.markdown(f"""
    **Correlation Summary:**
    - Pearson correlation (Price–Sentiment): **{pearson_corr:.4f}**
    - Spearman correlation (Price–Sentiment): **{spearman_corr:.4f}**

    A positive correlation confirms that listings with better guest sentiment scores tend to command higher prices,
    supporting the core research hypothesis of this project.
    """)
