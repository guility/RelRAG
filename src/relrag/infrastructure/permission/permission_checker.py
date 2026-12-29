"""Permission checker implementation - checks against Permission table."""

from uuid import UUID

from relrag.application.ports.unit_of_work import UnitOfWorkFactory
from relrag.domain.value_objects import PermissionAction


class RelRAGPermissionChecker:
    """Checks user permissions against Permission table and role actions."""

    def __init__(self, unit_of_work_factory: UnitOfWorkFactory) -> None:
        self._uow_factory = unit_of_work_factory

    async def check(self, user_id: str, collection_id: UUID, action: PermissionAction) -> bool:
        """Check if user has action on collection."""
        async with self._uow_factory() as uow:
            perm = await uow.permissions.get_for_collection(collection_id, user_id)
            if not perm:
                return False

            actions = perm.actions_override
            if actions is None:
                role_actions = await uow.roles.get_actions_for_role(perm.role_id)
                actions = role_actions

            return action.value in actions

    async def resolve_search_scope(self, user_id: str, requested_collection_id: UUID) -> list[UUID]:
        """Authorize the requested index and add public indexes for confidential searches.

        Public indexes are readable by any authenticated principal. A confidential
        index still requires an explicit effective READ grant; once authorized, its
        search scope includes all public indexes and that requested confidential index.
        """
        async with self._uow_factory() as uow:
            classification = await uow.collections.get_search_classification(requested_collection_id)
            if user_id == "anonymous":
                if classification not in ("public", "confidential"):
                    return []
                grants = await uow.permissions.list_readable_collections(user_id)
                return [requested_collection_id] if any(cid == requested_collection_id for cid, _ in grants) else []
            if classification == "public":
                return [requested_collection_id]
            if classification != "confidential":
                return []

            readable = await uow.permissions.list_readable_collections(user_id)
            if requested_collection_id not in {collection_id for collection_id, _ in readable}:
                return []

            public_indexes = await uow.collections.list_public_search_indexes()
            return [requested_collection_id, *public_indexes]
