"""LeaseProtocol — memory leasing for agents."""

import json
import os
import time
from pathlib import Path
from typing import Optional

from .models import Instinct, Lease


class LeaseProtocol:
    """Manages leasing of compressed memory modules between agents.
    
    In production, this would connect to a registry/marketplace.
    For now, it works with local module files that can be shared
    between agent instances.
    
    Module format (JSON):
    {
        "module_id": "react-expert-v1",
        "owner_id": "agent-abc",
        "description": "React best practices distilled from 100h of study",
        "instincts": [
            {"text": "...", "source_count": N, "categories": [...], ...},
        ],
        "price_per_hour": 0.05,
    }
    """

    def __init__(self, registry_path: str = "~/.prunemem/registry"):
        self.registry = Path(os.path.expanduser(registry_path))
        self.registry.mkdir(parents=True, exist_ok=True)

    def publish_module(self, module_id: str, instincts: list[Instinct],
                       owner_id: str = "self",
                       description: str = "",
                       price_per_hour: float = 0.05) -> Path:
        """Publish a memory module to the local registry."""
        module_path = self.registry / f"{module_id}.json"
        data = {
            "module_id": module_id,
            "owner_id": owner_id,
            "description": description,
            "instincts": [
                {
                    "text": i.text,
                    "source_count": i.source_count,
                    "categories": i.categories,
                    "confidence": i.confidence,
                    "created_at": i.created_at,
                    "id": i.id,
                }
                for i in instincts
            ],
            "price_per_hour": price_per_hour,
            "published_at": time.time(),
        }
        with open(module_path, "w") as f:
            json.dump(data, f, indent=2)
        return module_path

    def list_modules(self) -> list[dict]:
        """List all available modules in the registry."""
        modules = []
        for path in self.registry.glob("*.json"):
            try:
                with open(path) as f:
                    data = json.load(f)
                modules.append({
                    "module_id": data.get("module_id"),
                    "owner_id": data.get("owner_id"),
                    "description": data.get("description", ""),
                    "instinct_count": len(data.get("instincts", [])),
                    "price_per_hour": data.get("price_per_hour", 0.0),
                })
            except (json.JSONDecodeError, OSError):
                continue
        return modules

    def get_module(self, module_id: str) -> Optional[dict]:
        """Get a module's data by ID."""
        path = self.registry / f"{module_id}.json"
        if not path.exists():
            return None
        try:
            with open(path) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None

    def validate_lease(self, lease: Lease) -> bool:
        """Check if a lease is still valid (not expired, instincts intact)."""
        if not lease.is_active:
            return False
        if not lease.instincts:
            return False
        return True

    def lease_cost(self, instincts: list[Instinct],
                   duration_hours: float,
                   price_per_hour: float = 0.05) -> float:
        """Calculate lease cost."""
        return round(price_per_hour * duration_hours, 4)
