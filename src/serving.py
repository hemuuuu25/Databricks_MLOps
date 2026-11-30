"""
serving.py - Databricks Model Serving (cloud only).

Creates/updates a serverless CPU endpoint that serves a Unity Catalog model
version, checks its status and sends prediction requests to it.
Free Edition allows a small number of CPU endpoints (no GPU, no provisioned
throughput). "scale_to_zero" keeps it within the free limits.
"""

from src.config import Settings
from src.databricks_client import get_workspace_client


def _served_entity(settings: Settings, version):
    from databricks.sdk.service.serving import ServedEntityInput

    return ServedEntityInput(
        entity_name=settings.registered_model_full_name,
        entity_version=str(version),
        workload_size="Small",
        scale_to_zero_enabled=True,
    )


def deploy_model(settings: Settings, version) -> str:
    """Create the endpoint, or point the existing one at a new version.
    Returns immediately - the deployment itself takes several minutes."""
    from databricks.sdk.errors import NotFound
    from databricks.sdk.service.serving import EndpointCoreConfigInput

    if not settings.is_databricks:
        raise RuntimeError("Model Serving is only available in Databricks Connected Mode.")

    w = get_workspace_client(settings)
    name = settings.serving_endpoint
    entity = _served_entity(settings, version)
    try:
        w.serving_endpoints.get(name)
        w.serving_endpoints.update_config(name=name, served_entities=[entity])
        return f"Update requested: endpoint '{name}' -> version {version}"
    except NotFound:
        w.serving_endpoints.create(
            name=name,
            config=EndpointCoreConfigInput(name=name, served_entities=[entity]),
        )
        return f"Creation requested: endpoint '{name}' serving version {version}"


def endpoint_status(settings: Settings) -> dict:
    """Real status of the endpoint as reported by Databricks."""
    from databricks.sdk.errors import NotFound

    w = get_workspace_client(settings)
    try:
        ep = w.serving_endpoints.get(settings.serving_endpoint)
    except NotFound:
        return {"exists": False}

    ready = ep.state.ready.value if ep.state and ep.state.ready else "UNKNOWN"
    update = ep.state.config_update.value if ep.state and ep.state.config_update else "UNKNOWN"
    served = []
    if ep.config and ep.config.served_entities:
        for ent in ep.config.served_entities:
            served.append({
                "entity": ent.entity_name,
                "version": ent.entity_version,
                "state": ent.state.deployment.value if ent.state and ent.state.deployment else "",
                "message": ent.state.deployment_state_message if ent.state else "",
            })
    pending_version = None
    if ep.pending_config and ep.pending_config.served_entities:
        pending_version = ep.pending_config.served_entities[0].entity_version
    return {
        "exists": True,
        "name": ep.name,
        "ready": ready,
        "config_update": update,
        "served": served,
        "pending_version": pending_version,
        "url": f"{settings.databricks_host}/ml/endpoints/{ep.name}",
        "invocation_url": f"{settings.databricks_host}/serving-endpoints/{ep.name}/invocations",
    }


def served_version(settings: Settings):
    status = endpoint_status(settings)
    if status.get("exists") and status["served"]:
        return status["served"][0]["version"]
    return None


def query_endpoint(settings: Settings, records: list) -> list:
    """Send rows to the endpoint and return its predictions."""
    w = get_workspace_client(settings)
    response = w.serving_endpoints.query(name=settings.serving_endpoint,
                                         dataframe_records=records)
    return list(response.predictions)


def delete_endpoint(settings: Settings) -> str:
    w = get_workspace_client(settings)
    w.serving_endpoints.delete(settings.serving_endpoint)
    return f"Endpoint '{settings.serving_endpoint}' deleted"
