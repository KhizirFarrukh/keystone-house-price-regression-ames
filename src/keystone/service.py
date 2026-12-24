"""Web service: POST /estimate with what you know about a house."""

import os
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from keystone.typical import complete

COLUMN = {
    "first_floor_sf": "1st_flr_sf", "second_floor_sf": "2nd_flr_sf", "basement_sf": "total_bsmt_sf",
    "overall_quality": "overall_qual", "overall_condition": "overall_cond",
    "year_remodeled": "year_remod_add", "full_baths": "full_bath", "half_baths": "half_bath",
    "bedrooms": "bedroom_abvgr", "kitchen_quality": "kitchen_qual", "year_sold": "yr_sold",
}  # fmt: skip


class House(BaseModel):
    """Only the ground floor area is required. Everything else falls back to a typical house."""

    model_config = ConfigDict(extra="forbid")

    first_floor_sf: float = Field(ge=300, le=5000)
    second_floor_sf: float = Field(0, ge=0, le=3000)
    basement_sf: float | None = Field(None, ge=0, le=5000)
    lot_area: float | None = Field(None, ge=1000, le=250000)
    neighborhood: str | None = None
    overall_quality: int | None = Field(None, ge=1, le=10)
    overall_condition: int | None = Field(None, ge=1, le=10)
    year_built: int | None = Field(None, ge=1870, le=2010)
    year_remodeled: int | None = Field(None, ge=1950, le=2010)
    full_baths: int | None = Field(None, ge=0, le=4)
    half_baths: int | None = Field(None, ge=0, le=2)
    bedrooms: int | None = Field(None, ge=0, le=8)
    kitchen_quality: Literal["Po", "Fa", "TA", "Gd", "Ex"] | None = None
    garage_cars: int | None = Field(None, ge=0, le=4)
    fireplaces: int | None = Field(None, ge=0, le=4)
    central_air: bool | None = None
    year_sold: int = Field(2010, ge=2006, le=2010)

    @model_validator(mode="after")
    def dates_in_order(self):
        if self.year_built and self.year_built > self.year_sold:
            raise ValueError("year_built is after year_sold")
        if self.year_remodeled:
            if self.year_remodeled > self.year_sold:
                raise ValueError("year_remodeled is after year_sold")
            if self.year_built and self.year_remodeled < self.year_built:
                raise ValueError("year_remodeled is before year_built")
        return self


class Reason(BaseModel):
    topic: str
    effect_percent: float


class Estimate(BaseModel):
    price: int
    likely_low: int
    likely_high: int
    compared_with_average_price: int
    reasons: list[Reason]
    assumed: list[str]


def estimate(saved: dict, house: House) -> Estimate:
    if house.neighborhood and house.neighborhood not in saved["neighborhoods"]:
        raise ValueError(f"Unknown neighborhood. Choose from: {', '.join(saved['neighborhoods'])}")
    given = house.model_dump(exclude_none=True)
    facts = {COLUMN.get(k, k): float(v) if type(v) is int else v for k, v in given.items()}
    if "central_air" in facts:
        facts["central_air"] = "Y" if facts["central_air"] else "N"
    row = complete(saved["typical"], facts)
    log_price = float(saved["model"].predict(row)[0])
    table, base = saved["model"].contributions(row)
    effects = table.iloc[0].sort_values(key=abs, ascending=False)[:6]

    def dollars(value: float) -> int:
        return int(round(np.exp(value), -2))

    return Estimate(
        price=dollars(log_price),
        likely_low=dollars(log_price - saved["half_width"]),
        likely_high=dollars(log_price + saved["half_width"]),
        compared_with_average_price=dollars(base),
        reasons=[
            Reason(topic=k, effect_percent=round((np.exp(v) - 1) * 100, 1))
            for k, v in effects.items()
        ],
        assumed=sorted(set(House.model_fields) - set(house.model_fields_set)),
    )


@asynccontextmanager
async def load_model(app: FastAPI):
    app.state.saved = joblib.load(os.environ.get("KEYSTONE_MODEL", "models/keystone.joblib"))
    yield


app = FastAPI(title="Keystone", description="Ames house price estimates", lifespan=load_model)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": app.state.saved["name"]}


@app.get("/neighborhoods")
def neighborhoods() -> list[str]:
    return app.state.saved["neighborhoods"]


@app.post("/estimate")
def estimate_price(house: House) -> Estimate:
    try:
        return estimate(app.state.saved, house)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
