"""Market basket analysis, Item-CF, and hybrid recommendation modules."""

from src.recommendations.collaborative_filtering import (
    ItemCFModel,
    build_item_cf_model,
    get_hybrid_recommendations,
    get_similar_products,
)
from src.recommendations.market_basket import (
    MarketBasketResult,
    build_basket_matrix,
    run_market_basket_analysis,
)
from src.recommendations.recommender import (
    get_cross_sell_opportunities,
    get_frequently_purchased_products,
    get_personalized_recommendations,
    get_product_recommendations,
)

__all__ = [
    "ItemCFModel",
    "MarketBasketResult",
    "build_basket_matrix",
    "build_item_cf_model",
    "get_cross_sell_opportunities",
    "get_frequently_purchased_products",
    "get_hybrid_recommendations",
    "get_personalized_recommendations",
    "get_product_recommendations",
    "get_similar_products",
    "run_market_basket_analysis",
]
