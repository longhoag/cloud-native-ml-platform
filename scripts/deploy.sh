#!/bin/bash

# Deployment script for Cloud-Native ML Platform

set -e

ENVIRONMENT=${1:-development}
PLATFORM=${2:-local}

echo "🚀 Deploying ML Platform..."
echo "Environment: $ENVIRONMENT"
echo "Platform: $PLATFORM"

case $PLATFORM in
    "local")
        echo "🏠 Deploying locally with Docker Compose..."
        docker-compose down
        docker-compose build
        docker-compose up -d
        echo "✅ Local deployment complete!"
        echo "🌐 API available at: http://localhost:8000"
        echo "🎯 Web UI available at: http://localhost:3000"
        ;;
    
    "aws")
        echo "☁️ Deploying to AWS..."
        
        # Build and push Docker image to ECR
        aws ecr get-login-password --region us-west-2 | docker login --username AWS --password-stdin $AWS_ACCOUNT_ID.dkr.ecr.us-west-2.amazonaws.com
        docker build -t ml-platform .
        docker tag ml-platform:latest $AWS_ACCOUNT_ID.dkr.ecr.us-west-2.amazonaws.com/ml-platform:latest
        docker push $AWS_ACCOUNT_ID.dkr.ecr.us-west-2.amazonaws.com/ml-platform:latest
        
        # Deploy CloudFormation stack
        aws cloudformation deploy \
            --template-file infrastructure/aws/cloudformation.yml \
            --stack-name ml-platform-$ENVIRONMENT \
            --capabilities CAPABILITY_IAM \
            --parameter-overrides Environment=$ENVIRONMENT
        
        echo "✅ AWS deployment complete!"
        ;;
    
    "gcp")
        echo "☁️ Deploying to Google Cloud Platform..."
        
        # Build and push to Container Registry
        docker build -t gcr.io/$GCP_PROJECT_ID/ml-platform .
        docker push gcr.io/$GCP_PROJECT_ID/ml-platform
        
        # Deploy to Cloud Run
        gcloud run deploy ml-platform \
            --image gcr.io/$GCP_PROJECT_ID/ml-platform \
            --platform managed \
            --region us-central1 \
            --allow-unauthenticated
        
        echo "✅ GCP deployment complete!"
        ;;
    
    "terraform")
        echo "🏗️ Deploying with Terraform..."
        cd infrastructure/terraform
        terraform init
        terraform plan -var="environment=$ENVIRONMENT"
        terraform apply -auto-approve -var="environment=$ENVIRONMENT"
        cd ../..
        echo "✅ Terraform deployment complete!"
        ;;
    
    *)
        echo "❌ Unknown platform: $PLATFORM"
        echo "Available platforms: local, aws, gcp, terraform"
        exit 1
        ;;
esac

echo "🎉 Deployment completed successfully!"
