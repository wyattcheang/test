import os
import logging
import traceback
from typing import Any
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

from gql import Client, gql
from graphql import DocumentNode
from requests import RequestException
from gql.transport.requests import RequestsHTTPTransport

from core.utils import safe_parse_iso_datetime
from core.structures.models import (
    RaceModel,
    RaceResultModel,
    RaceResultsModel,
    ResultModel,
)
from core.managers import LocalStorageManager
from .query import (
    UPSERT_RACE,
    UPSERT_RACE_RESULT,
    GET_RACES,
    GET_RACE_RESULT,
    GET_RACEIDS,
    GET_DROP_SIMULATION_RACEIDS,
    UPSERT_DROP_SIMULATION_RACE,
    GET_RACE_RESULT_EXTRA_INFO,
)

load_dotenv()


class GraphQLClient:
    def __init__(
        self,
        use_dev_url: bool = False,
        fetch_schema: bool = False,
        save_local: bool = False,
        root_path: Path | None = None,
        logger: logging.Logger = None,
    ):
        root_path = root_path if root_path else Path(os.getenv("PYTHONPATH"))
        url = os.getenv("GRAPHQL_DEV_URL") if use_dev_url else os.getenv("GRAPHQL_URL")
        self.transport = RequestsHTTPTransport(
            url=url,
            verify=True,
            retries=3,
            timeout=30,
        )
        self.client = Client(
            transport=self.transport, fetch_schema_from_transport=fetch_schema
        )
        self.save_local = save_local
        self.logger = logger or logging.getLogger(self.__class__.__name__)
        self.local_storage = LocalStorageManager(root_path)

    @staticmethod
    def generate_query_variables(
        type: str,
        is_production: bool,
        server_index: int,
        raceids: list[int] | None = None,
        tracks: list[int] | None = None,
        start_date: int | None = None,
        end_date: int | None = None,
        start_updated_at: datetime | None = None,
        end_updated_at: datetime | None = None,
        split_by_year: bool = True,
    ) -> list[dict[str, Any]]:
        """Generate query variable sets, optionally split by year."""

        # --- handle datetime parsing ---
        if start_updated_at:
            if (start_updated_at := safe_parse_iso_datetime(start_updated_at)) is None:
                print("Error parsing start_updated_at, default to None")
            else:
                start_updated_at = start_updated_at.isoformat()

        if end_updated_at:
            if (end_updated_at := safe_parse_iso_datetime(end_updated_at)) is None:
                print("Error parsing end_updated_at, default to None")
            else:
                end_updated_at = end_updated_at.isoformat()

        # --- default dates ---
        if not start_date:
            start_date = 20100101
        if not end_date:
            end_date = int(datetime.today().strftime("%Y%m%d"))

        variables_list: list[dict[str, Any]] = []

        if split_by_year:
            # --- split by year ---
            start_year = int(str(start_date)[:4])
            end_year = int(str(end_date)[:4])

            for year in range(start_year, end_year + 1):
                year_start = int(f"{year}0101")
                year_end = int(f"{year}1231")
                if year == start_year:
                    year_start = start_date
                if year == end_year:
                    year_end = end_date

                variables_list.append(
                    {
                        "type": type,
                        "raceids": raceids,
                        "tracks": tracks,
                        "isProduction": is_production,
                        "serverIndex": server_index,
                        "startDate": year_start,
                        "endDate": year_end,
                        "startUpdatedAt": start_updated_at,
                        "endUpdatedAt": end_updated_at,
                    }
                )
        else:
            # --- single block ---
            variables_list.append(
                {
                    "type": type,
                    "raceids": raceids,
                    "tracks": tracks,
                    "isProduction": is_production,
                    "serverIndex": server_index,
                    "startDate": start_date,
                    "endDate": end_date,
                    "startUpdatedAt": start_updated_at,
                    "endUpdatedAt": end_updated_at,
                }
            )

        return variables_list

    def is_server_available(self) -> bool:
        """Quick check if GraphQL server is available"""
        try:
            # Try a simple introspection query or ping
            self.client.execute_sync(gql("""{ __typename }"""))
            return True
        except Exception as e:
            self.logger.error(f"Failed to check GraphQL server: {e}")
            return False

    def _fetch_raceids(
        self, query: DocumentNode, variables: dict[str, Any], key: str
    ) -> list[int]:
        raceids: list[int] = []
        try:
            result = self.client.execute(query, variable_values=variables)
            raceids = [int(race["raceid"]) for race in result.get(key, [])]
        except RequestException as e:
            self.logger.warning(f"[GraphQL] HTTP error in get simulated raceid: {e}")
        except Exception as e:
            self.logger.warning(f"[GraphQL] Failed ...: {e}\n{traceback.format_exc()}")
        return raceids

    def _fetch_race_query(
        self, variables: dict, query: DocumentNode | None = None
    ) -> list[RaceModel]:
        query = query if query is not None else GET_RACES
        try:
            result = self.client.execute(query, variable_values=variables)
            races_raw = result.get("races", [])
            return [RaceModel(**race) for race in races_raw]
        except RequestException as e:
            self.logger.warning(f"[GraphQL] HTTP error in get_base_races: {e}")
        except Exception as e:
            self.logger.warning(f"[GraphQL] Failed ...: {e}\n{traceback.format_exc()}")
        return []

    def _fetch_race_result_query(self, variables: dict) -> list[RaceResultModel]:
        query = GET_RACE_RESULT
        try:
            result = self.client.execute(query, variable_values=variables)
            races_raw = result.get("raceResult", [])
            return [
                RaceResultModel(
                    race=RaceModel(**race["race"]), result=ResultModel(**race["result"])
                )
                for race in races_raw
            ]
        except RequestException as e:
            self.logger.warning(f"[GraphQL] HTTP error in get_base_races: {e}")
        except Exception as e:
            self.logger.warning(f"[GraphQL] Failed ...: {e}\n{traceback.format_exc()}")
        return []

    def get_races(
        self,
        raceids: list[int] | None = None,
        tracks: list[int] | None = None,
        type: str | None = None,
        start_date: int | None = None,
        end_date: int | None = None,
    ) -> list[RaceModel]:
        if raceids:
            raceids = [str(raceid) for raceid in raceids]
        variables = {
            "raceids": raceids,
            "tracks": tracks,
            "type": type,
            "startDate": start_date,
            "endDate": end_date,
        }
        print(variables)
        return self._fetch_race_query(variables)

    def get_races_by_dates(
        self, start_date: int, end_date: int, type: str | None = None
    ) -> list[RaceModel]:
        variables = {
            "type": type,
            "startDate": start_date,
            "endDate": end_date,
        }
        return self._fetch_race_query(variables)

    def get_races_by_tracks(
        self,
        tracks: list[int],
        type: str | None = None,
        start_date: int | None = None,
        end_date: int | None = None,
    ):
        variables = {
            "tracks": tracks,
            "type": type,
            "startDate": start_date,
            "endDate": end_date,
        }

        return self._fetch_race_query(variables)

    def get_drop_simulation_raceids(
        self,
        tracks: list[int] | None = None,
        type: str | None = None,
        start_date: int | None = None,
        end_date: int | None = None,
    ) -> list[int]:
        query = GET_DROP_SIMULATION_RACEIDS
        tracks = [] if tracks is None else tracks
        variables = {
            "tracks": tracks,
            "type": type,
            "startDate": start_date,
            "endDate": end_date,
        }
        return self._fetch_raceids(query=query, variables=variables, key="extraRaces")

    def get_simulated_raceids(
        self,
        type: str | None = None,
        tracks: list[int] | None = None,
        start_date: int | None = None,
        end_date: int | None = None,
        start_updated_at: datetime | None = None,
        end_updated_at: datetime | None = None,
        server_index: int = 0,
    ) -> list[int]:
        start_updated_at = (
            start_updated_at.isoformat()
            if isinstance(start_updated_at, datetime)
            else start_updated_at
        )
        end_updated_at = (
            end_updated_at.isoformat()
            if isinstance(end_updated_at, datetime)
            else end_updated_at
        )
        query = GET_RACEIDS
        variables = {
            "type": type,
            "tracks": tracks,
            "startDate": start_date,
            "endDate": end_date,
            "startUpdatedAt": start_updated_at,
            "endUpdatedAt": end_updated_at,
            "serverIndex": server_index,
        }
        return self._fetch_raceids(query=query, variables=variables, key="races")

    def upsert_drop_simulation_race(
        self,
        raceid: int | str,
        reason: str = "race_not_started_yet",
    ) -> bool:
        query = UPSERT_DROP_SIMULATION_RACE
        variables = {
            "raceid": str(raceid),
            "value": reason,
        }
        try:
            self.client.execute(query, variable_values=variables)
            return True
        except (RequestException, Exception) as e:
            self.logger.warning(f"[GraphQL] Upsert race_info failed: {e}")
        return False

    def get_races_by_ids(self, raceids: list[int]) -> list[RaceModel]:
        raceids = [str(raceid) for raceid in raceids]
        variables = {
            "raceids": raceids,
        }
        return self._fetch_race_query(variables)

    def get_race_result(
        self,
        is_production: bool,
        server_index: int,
        type: str,
        raceids: list[int] | None = None,
        tracks: list[int] | None = None,
        start_date: int | None = None,
        end_date: int | None = None,
        start_updated_at: datetime | None = None,
        end_updated_at: datetime | None = None,
    ) -> list[RaceResultsModel]:
        """Client-side batching to avoid fetching too many results in one query."""
        results: list[RaceResultsModel] = []

        # Generate query variable sets
        query_variables = self.generate_query_variables(
            type=type,
            is_production=is_production,
            server_index=server_index,
            raceids=raceids,
            tracks=tracks,
            start_date=start_date,
            end_date=end_date,
            start_updated_at=start_updated_at,
            end_updated_at=end_updated_at,
            split_by_year=True,
        )

        # Execute each chunk
        for variables in query_variables:
            chunk = self._fetch_race_result_query(variables)
            if chunk:
                results.extend(chunk)

        return results

    def get_race_extra_info(
        self,
        is_production: bool,
        server_index: int,
        type: str,
        raceids: list[int] | None = None,
        tracks: list[int] | None = None,
        start_date: int | None = None,
        end_date: int | None = None,
        start_updated_at: datetime | None = None,
        end_updated_at: datetime | None = None,
    ):
        """Fetch race extraInfo fields in yearly batches using GraphQL."""
        results: dict[int, dict] = {}

        # Generate query variable sets
        query_variables = self.generate_query_variables(
            type=type,
            is_production=is_production,
            server_index=server_index,
            raceids=raceids,
            tracks=tracks,
            start_date=start_date,
            end_date=end_date,
            start_updated_at=start_updated_at,
            end_updated_at=end_updated_at,
            split_by_year=True,
        )

        # Execute each chunk
        for variables in query_variables:
            try:
                result = self.client.execute(
                    GET_RACE_RESULT_EXTRA_INFO, variable_values=variables
                )
                races_raw = result.get("raceResult", [])

                for race in races_raw:
                    raceid = race.get("race", {}).get("raceid")
                    result_data = race.get("result") or {}
                    extra_info = result_data.get(
                        "extraInfo"
                    )  # ✅ FIXED key to match GraphQL case

                    if raceid is not None:
                        raceid = int(raceid)
                        results[raceid] = extra_info

            except RequestException as e:
                self.logger.warning(f"[GraphQL] HTTP error in get_race_extra_info: {e}")
            except Exception as e:
                self.logger.warning(
                    f"[GraphQL] Failed in get_race_extra_info: {e}\n{traceback.format_exc()}"
                )

        return results

    def upsert_race(self, data: RaceModel) -> bool:
        data_dict = data.model_dump()
        data_dict["raceid"] = str(data_dict["raceid"])

        query = UPSERT_RACE
        variables = {**data_dict}

        try:
            self.client.execute(query, variable_values=variables)
            return True
        except (RequestException, Exception) as e:
            self.logger.warning(f"[GraphQL] Upsert race_info failed: {e}")
            try:
                self.local_storage.save_race(data)
                self.local_storage.save_failed_operation(
                    "upsert_race", variables, str(e), data
                )
                self.logger.info(f"Race {data.raceid} saved locally for later retry")
                return True
            except Exception as e:
                self.logger.warning(f"[GraphQL] Save race_info locally failed: {e}")
            return False

    def upsert_race_result(self, data: RaceResultModel) -> bool:
        data_dict = data.model_dump(
            mode="json",
            by_alias=True,
            exclude_none=True,
            exclude={"track": True, "triggers": [{"time"}]},
        )
        data_dict["race"]["raceid"] = str(data_dict["race"]["raceid"])
        query = UPSERT_RACE_RESULT
        variables = {"data": data_dict}

        try:
            self.client.execute(query, variable_values=variables)
            return True
        except (RequestException, Exception) as e:
            self.logger.warning(f"[GraphQL] Upsert upsert_race_result failed: {e}")
            try:
                self.local_storage.save_race_result(data)
                self.local_storage.save_failed_operation(
                    "upsert_race_result", variables, str(e), data
                )
                self.logger.info(
                    f"Race result {data.raceid} saved locally for later retry"
                )
                return True
            except Exception as e:
                self.logger.warning(f"[GraphQL] Save race_result locally failed: {e}")
            return False

    def retry_failed_operations(self) -> dict:
        """Retry all failed operations when server is back online"""
        if not self.local_storage:
            return {"success": 0, "failed": 0, "errors": []}

        if not self.is_server_available():
            self.logger.warning("Server still unavailable, skipping retry")
            return {"success": 0, "failed": 0, "errors": ["Server unavailable"]}

        failed_ops = self.local_storage.get_failed_operations()
        success_count = 0
        failed_count = 0
        errors = []

        for op in failed_ops:
            try:
                op_type = op["operation_type"]
                variables = op["variables"]

                if op_type == "upsert_race":
                    query = UPSERT_RACE
                    _ = self.client.execute(query, variable_values=variables)
                elif op_type == "upsert_race_result":
                    query = UPSERT_RACE_RESULT
                    _ = self.client.execute(query, variable_values=variables)
                else:
                    continue

                # If successful, remove the failed operation file
                op_file = f"{op_type}_{op['timestamp']}.json"
                self.local_storage.remove_failed_operation(op_file)
                success_count += 1
                self.logger.info(f"Successfully retried {op_type}")

            except Exception as e:
                failed_count += 1
                error_msg = (
                    f"Failed to retry {op.get('operation_type', 'unknown')}: {e}"
                )
                errors.append(error_msg)
                self.logger.error(error_msg)

        return {"success": success_count, "failed": failed_count, "errors": errors}
