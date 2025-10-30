import re
import cv2
import pandas as pd
from typing import Literal
from .models import FlattenRaceResult
from .detections import ObjectDetection


def draw_boxes_for_seq(image, objs: list[ObjectDetection]):
    for obj in objs:
        label = obj.name
        color = obj.color
        scale_factor = 1
        thickness = 2

        if label == "HORSE":
            scale_factor = 0.9
            thickness = 4

        if label == "TRUCK":
            scale_factor = 1.2

        # Draw rectangle on the image
        scaled_bb = obj.bb.scale(scale_factor=scale_factor)

        cv2.rectangle(
            img=image,
            pt1=(scaled_bb.xmin, scaled_bb.ymin),
            pt2=(scaled_bb.xmax, scaled_bb.ymax),
            color=color,
            thickness=thickness,
        )  # Green color box with thickness 2

        # Compute the arrow direction
        start, end = obj.get_arrow_coordinate(
            scale_factor=scale_factor, arrow_length=25
        )

        cv2.arrowedLine(
            img=image,
            pt1=start,
            pt2=end,
            color=color,
            thickness=4,
            tipLength=0.4,
        )
    return image


def flatten_race_results_to_df(
    results: list[FlattenRaceResult],
    drop_direction: bool = False,
    agg: Literal["first", "min", "max", "mean"] = "first",  # or "min" / "max" / "mean"
) -> pd.DataFrame:
    """
    Convert a list of FlattenRaceResult into a DataFrame.
    Rows = raceid, Columns = trigger property, Values = trigger.time

    Args:
        results: List of FlattenRaceResult objects.
        drop_direction: If True, strip direction suffix (LEFT, RIGHT, FRONT, BACK, FL, FR, BL, BR).
        agg: Aggregation when multiple triggers collapse into same property
             ('first', 'min', 'max', 'mean').

    Returns:
        pd.DataFrame
    """

    direction_pattern = re.compile(
        r"\b(LEFT|RIGHT|FRONT|BACK|FL|FR|BL|BR)\b", re.IGNORECASE
    )

    def normalize_property(prop: str) -> str:
        if not drop_direction:
            return prop.strip()
        return direction_pattern.sub("", prop).strip()

    records = []
    updated_at = {}
    meta_info = {}
    for fr in results:
        raceid = fr.raceid
        course = 0 if fr.course == -999 else fr.course
        updated_at[raceid] = fr.updated_at
        meta_info[raceid] = f"T{fr.track_str}D{fr.distance}C{course}"
        for trig in fr.triggers:
            if trig.time is not None:
                key = normalize_property(trig.property)
                records.append({"raceid": raceid, "property": key, "time": trig.time})

    if not records:
        df = pd.DataFrame(columns=["raceid"])
    else:
        df = pd.DataFrame(records)

        # Aggregate duplicates per raceid-property pair
        if agg != "first":
            agg_func = {
                "min": "min",
                "max": "max",
                "mean": "mean",
            }.get(agg, "first")
            df = df.groupby(["raceid", "property"], as_index=False)["time"].agg(
                agg_func
            )
        else:
            df = df.drop_duplicates(subset=["raceid", "property"], keep="first")

        # Pivot to raceid as rows, property as columns
        df = df.pivot(index="raceid", columns="property", values="time").sort_index()

    # ✅ Add Meta column
    meta_series = pd.Series(meta_info, name="Meta")
    df = df.join(meta_series, how="left")

    # Add Updated column
    updated_at_series = pd.Series(updated_at, name="Updated At")
    df = df.join(updated_at_series, how="left")

    df = df.reset_index()
    return df
