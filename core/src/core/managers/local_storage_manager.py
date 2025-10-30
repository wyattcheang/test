import json
import logging
from typing import Any
from pathlib import Path
from datetime import datetime

from ..structures.models import RaceModel, RaceResultModel


class LocalStorageManager:
    """Handles local file storage for GraphQL operations when server is unavailable"""

    def __init__(self, root_path: Path | None = None):
        root_path = Path(root_path) if root_path else Path.cwd()
        self.storage_dir = root_path / "recovery"
        self.storage_dir.mkdir(exist_ok=True)

        # Create subdirectories for different data types
        (self.storage_dir / "queries").mkdir(exist_ok=True)
        (self.storage_dir / "failed_operations").mkdir(exist_ok=True)

    def save_race(self, race_data: RaceModel) -> bool:
        """Save race data locally"""
        try:
            race_data.save_local(self.storage_dir)
            logging.info("Race saved successfully")
            return True
        except Exception as e:
            logging.error("Failed to save race locally: %s", e)
            return False

    def save_race_result(self, race_result: RaceResultModel) -> bool:
        """Save race result data locally"""
        try:
            race_result.save_local(self.storage_dir)
            logging.info("Race saved successfully")
            return True
        except Exception as e:
            logging.error("Failed to save race locally: %s", e)
            return False

    def save_failed_operation(
        self,
        operation_type: str,
        variables: dict[str, Any],
        error: str,
        data: Any | None = None,
    ) -> bool:
        """Save failed GraphQL operation for later retry"""
        try:
            timestamp = datetime.now().isoformat()
            filename = f"{operation_type}_{timestamp}.json"
            filepath = self.storage_dir / "failed_operations" / filename

            failed_op = {
                "operation_type": operation_type,
                "timestamp": timestamp,
                "variables": variables,
                "error": str(error),
                "data": data.model_dump() if hasattr(data, "model_dump") else data,
            }

            with open(filepath, "w") as f:
                json.dump(failed_op, f, indent=2, default=str)
            return True
        except Exception as e:
            logging.error(f"Failed to save failed operation: {e}")
            return False

    def save_query_result(
        self, query_type: str, variables: dict[str, Any], result: list[Any]
    ) -> bool:
        """Save query results locally for offline access"""
        try:
            timestamp = datetime.now().isoformat()
            filename = f"{query_type}_{timestamp}.json"
            filepath = self.storage_dir / "queries" / filename

            query_data = {
                "query_type": query_type,
                "timestamp": timestamp,
                "variables": variables,
                "result": [
                    item.model_dump() if hasattr(item, "model_dump") else item
                    for item in result
                ],
            }

            with open(filepath, "w") as f:
                json.dump(query_data, f, indent=2, default=str)
            return True
        except Exception as e:
            logging.error(f"Failed to save query result: {e}")
            return False

    def get_failed_operations(self) -> list[dict[str, Any]]:
        """Retrieve all failed operations for retry"""
        failed_ops = []
        failed_ops_dir = self.storage_dir / "failed_operations"

        for file_path in failed_ops_dir.glob("*.json"):
            try:
                with open(file_path, "r") as f:
                    failed_ops.append(json.load(f))
            except Exception as e:
                logging.error(f"Failed to read failed operation {file_path}: {e}")

        return failed_ops

    def remove_failed_operation(self, operation_file: str) -> bool:
        """Remove successfully retried operation"""
        try:
            filepath = self.storage_dir / "failed_operations" / operation_file
            filepath.unlink()
            return True
        except Exception as e:
            logging.error(f"Failed to remove operation file: {e}")
            return False

    def get_latest_query_result(self, query_type: str) -> dict[str, Any] | None:
        """Get the most recent cached query result"""
        queries_dir = self.storage_dir / "queries"
        matching_files = list(queries_dir.glob(f"{query_type}_*.json"))

        if not matching_files:
            return None

        # Sort by modification time, get the latest
        latest_file = max(matching_files, key=lambda x: x.stat().st_mtime)

        try:
            with open(latest_file, "r") as f:
                return json.load(f)
        except Exception as e:
            logging.error(f"Failed to read cached query result: {e}")
            return None
