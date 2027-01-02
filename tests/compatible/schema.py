"""Verify the portable examples and, optionally, real HTTP responses."""

import json
import re
from collections import Counter
from importlib import import_module
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from jsonschema import Draft202012Validator, FormatChecker
from openapi_spec_validator import OpenAPIV31SpecValidator


class Schema:
    def __init__(self) -> None:
        root = Path(__file__).resolve().parents[2] / "docs" / "compatible-api"
        suite = json.loads((root / "relrag-compatible-api.cases.json").read_text())
        self.api = import_module("yaml").safe_load((root / suite["schema_file"]).read_text())
        self.checker = FormatChecker()
        assert {"date-time", "uuid"} <= self.checker.checkers.keys()
        self.checker.checks("uri-reference", raises=ValueError)(self.link)
        self.responses: Counter[str] = Counter()
        OpenAPIV31SpecValidator(self.api).validate()
        assert self.api["info"]["version"] == suite["version"]
        for schema in self.api["components"]["schemas"].values():
            Draft202012Validator.check_schema(schema)
        examples = suite["cases"]
        assert len(examples) == len({c["id"] for c in examples}) == 112
        for example in examples:
            validator = self.validator({"$ref": "#/components/schemas/" + example["schema"]})
            assert validator.is_valid(example["instance"]) == example["valid"], example["id"]
        self.example_count = len(examples)

    @staticmethod
    def link(value: object) -> bool:
        if not isinstance(value, str):
            return True
        parsed = urlsplit(value)
        _ = parsed.port
        if re.search(r"%(?![0-9a-fA-F]{2})", value):
            return False
        if parsed.scheme:
            return parsed.scheme == "https" and bool(parsed.hostname)
        return not parsed.netloc and value.startswith("/")

    def validator(self, schema: dict[str, Any]) -> Draft202012Validator:
        return Draft202012Validator(
            {"components": self.api["components"], **schema}, format_checker=self.checker
        )

    def component(self, item: dict[str, Any]) -> dict[str, Any]:
        if "$ref" in item:
            _, _, section, name = item["$ref"].split("/")
            return dict(self.api["components"][section][name])
        return item

    def check(
        self, method: str, path: str, status: int, headers: httpx.Headers, body: object
    ) -> None:
        path = "/v1/" + path.rsplit("/v1/", 1)[-1]
        matches = [
            (key, value[method.lower()])
            for key, value in self.api["paths"].items()
            if method.lower() in value and re.fullmatch(re.sub(r"\{[^}]+\}", "[^/]+", key), path)
        ]
        ((template, operation),) = matches
        responses = operation["responses"]
        response = self.component(
            responses[str(status)] if str(status) in responses else responses["default"]
        )
        for name, raw in response.get("headers", {}).items():
            header = self.component(raw)
            value: str | int | None = headers.get(name.lower())
            if header.get("required"):
                assert value is not None, (method, template, status, name)
            if value is not None:
                if header["schema"].get("type") == "integer":
                    value = int(value)
                assert self.validator(header["schema"]).is_valid(value), (
                    method,
                    template,
                    status,
                    name,
                )
        schema = response.get("content", {}).get("application/json", {}).get("schema")
        if schema:
            error = next(self.validator(schema).iter_errors(body), None)
            # Do not dump a response, signed URL or the exception's instance.
            if error is not None:
                raise AssertionError((method, template, status, error.json_path, error.validator))
        self.responses[operation["operationId"]] += 1

    async def response(self, result: httpx.Response) -> None:
        await result.aread()
        kind = result.headers.get("content-type", "").partition(";")[0]
        self.check(
            result.request.method,
            result.request.url.path,
            result.status_code,
            result.headers,
            result.json() if result.content and kind == "application/json" else None,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("This check requires Python assertions")
    print(f"{Schema().example_count} schema examples verified")
