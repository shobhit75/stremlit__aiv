# Sends the Mem0 key to Vercel without saving it in Terraform state or plan files.
# Needs Terraform 1.11+.
terraform {
  required_version = ">= 1.11"
  required_providers {
    vercel = {
      source  = "vercel/vercel"
      version = "~> 5.0"
    }
  }
}

# Reads the access token from the VERCEL_API_TOKEN environment variable
provider "vercel" {}

variable "team_id" {
  type    = string
  default = "team_hNCX9fyS83OZfMylj5fIEntN"
}

variable "mem0_api_key" {
  type      = string
  sensitive = true
  ephemeral = true
  validation {
    condition     = length(var.mem0_api_key) > 0
    error_message = "Set TF_VAR_mem0_api_key first."
  }
}

variable "key_version" {
  type        = number
  default     = 1
  description = "Increase this after changing the key, so Terraform sends it again."
}

resource "vercel_project" "agent" {
  name    = "actual-ai"
  team_id = var.team_id
}

resource "vercel_project_environment_variable" "mem0" {
  project_id       = vercel_project.agent.id
  team_id          = var.team_id
  key              = "MEM0_API_KEY"
  value_wo         = var.mem0_api_key
  value_wo_version = var.key_version
  sensitive        = true
  target           = ["production", "preview"]
}
