import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt


from recommender import load_and_preprocess_data, ZomatoRecommender

st.set_page_config(
    page_title="Restaurant Recommendation System",
    page_icon="",
    layout="wide"
)

DATASET_PATH = "Zomato_Kolkata_Cleaned.csv"

try:
    data = load_and_preprocess_data(DATASET_PATH)
    recommender = ZomatoRecommender(data)

except FileNotFoundError:
    st.error(
        "Cleaned dataset not found. "
        "Make sure Zomato_Kolkata_Cleaned.csv is in the same folder as app.py."
    )
    st.stop()

st.title("Restaurant Recommendation System")

st.write(
    "Find restaurants based on your preferences such as "
    "location, cuisine, budget and rating."
)

st.sidebar.header(" Your Preferences")

areas = sorted(
    data["Area"]
    .dropna()
    .astype(str)
    .unique()
)

selected_area = st.sidebar.selectbox(
    "Select Area",
    ["Any Area"] + areas
)

cuisine_values = set()

for value in data["Cuisines"].dropna():
    for cuisine in str(value).split(","):
        cuisine_values.add(cuisine.strip())

cuisines = sorted(cuisine_values)

selected_cuisine = st.sidebar.selectbox(
    "Select Cuisine",
    ["Any Cuisine"] + cuisines
)

max_dataset_cost = int(
    data["AverageCost"].dropna().max()
)

selected_budget = st.sidebar.number_input(
    "Maximum Budget",
    min_value=0,
    max_value=max_dataset_cost,
    value=min(1000, max_dataset_cost),
    step=100
)

selected_rating = st.sidebar.slider(
    "Minimum Rating",
    min_value=0.0,
    max_value=5.0,
    value=4.0,
    step=0.1
)

veg_only = st.sidebar.checkbox(
    "Vegetarian Only"
)

home_delivery = st.sidebar.checkbox(
    "Home Delivery Required"
)
takeaway = st.sidebar.checkbox(
    "Takeaway Required"
)

number_of_results = st.sidebar.slider(
    "Number of Recommendations",
    min_value=1,
    max_value=10,
    value=5
)

if st.sidebar.button("Find Restaurants"):

    area = None if selected_area == "Any Area" else selected_area

    cuisine = (
        None
        if selected_cuisine == "Any Cuisine"
        else selected_cuisine
    )

    recommendations = recommender.get_recommendations_by_preferences(
        area=area,
        cuisines=cuisine,
        veg_only=True if veg_only else None,
        max_cost=selected_budget,
        min_rating=selected_rating,
        home_delivery=True if home_delivery else None,
        takeaway=True if takeaway else None,
        sort_by="rating",
        n=number_of_results
    )

    st.subheader("Recommended Restaurants")

    if recommendations.empty:

        st.warning(
            "No restaurants found matching your preferences. "
            "Try changing your filters."
        )

    else:

        st.success(
            f"Found {len(recommendations)} restaurant(s) for you!"
        )

        for _, restaurant in recommendations.iterrows():

            st.markdown("---")

            col1, col2 = st.columns([3, 1])

            with col1:

                st.markdown(
                    f"### {restaurant['Name']}"
                )

                st.write(
                    f" **Area:** {restaurant['Area']}"
                )

                st.write(
                    f" **Cuisine:** {restaurant['Cuisines']}"
                )

                st.write(
                    f" **Average Cost:** ₹{restaurant['AverageCost']}"
                )

            with col2:

                st.metric(
                    "Dinner Rating",
                    f"{restaurant['Dinner Ratings']:.1f} ⭐"
                )

                st.metric(
                    "Delivery Rating",
                    f"{restaurant['Delivery Ratings']:.1f} ⭐"
                )

st.markdown("---")

st.subheader("Dataset Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Restaurants",
        len(data)
    )

with col2:
    st.metric(
        "Average Dinner Rating",
        f"{data['Dinner Ratings'].mean():.2f} "
    )

with col3:
    st.metric(
        "Number of Areas",
        data["Area"].nunique()
    )

st.markdown("---")

st.subheader("Data Mining Visualizations")

col1, col2 = st.columns(2)

with col1:

    st.write("###  Top Areas")

    area_counts = data["Area"].value_counts().head(8)

    fig1, ax1 = plt.subplots(figsize=(5, 3))

    area_counts.plot(
        kind="bar",
        ax=ax1
    )

    ax1.set_xlabel("")
    ax1.set_ylabel("Restaurants")
    ax1.set_title("Restaurants by Area", fontsize=12)

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    st.pyplot(fig1, use_container_width=False)

with col2:

    st.write("###  Ratings")

    fig2, ax2 = plt.subplots(figsize=(5, 3))

    data["Dinner Ratings"].dropna().plot(
        kind="hist",
        bins=8,
        ax=ax2
    )

    ax2.set_xlabel("Rating")
    ax2.set_ylabel("Restaurants")
    ax2.set_title("Rating Distribution", fontsize=12)

    plt.tight_layout()

    st.pyplot(fig2, use_container_width=False)

st.write("###  Average Cost")

fig3, ax3 = plt.subplots(figsize=(6, 3))

data["AverageCost"].dropna().plot(
    kind="hist",
    bins=10,
    ax=ax3
)

ax3.set_xlabel("Average Cost")
ax3.set_ylabel("Restaurants")
ax3.set_title("Restaurant Cost Distribution", fontsize=12)

plt.tight_layout()

st.pyplot(fig3, use_container_width=False)